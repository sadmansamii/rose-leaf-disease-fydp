import ai.onnxruntime.*;
import java.io.*;
import java.nio.FloatBuffer;
import java.util.*;

public class OrtBench {
    private static double readVmRssMb() {
        try (BufferedReader br = new BufferedReader(new FileReader("/proc/self/status"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("VmRSS:")) {
                    String[] parts = line.trim().split("\\s+");
                    if (parts.length >= 2) {
                        return Double.parseDouble(parts[1]) / 1024.0;
                    }
                }
            }
        } catch (Exception ignored) {}
        return -1.0;
    }

    private static double percentile(double[] sorted, double p) {
        if (sorted.length == 0) return 0.0;
        double idx = (p / 100.0) * (sorted.length - 1);
        int lo = (int) Math.floor(idx);
        int hi = (int) Math.ceil(idx);
        if (lo == hi) return sorted[lo];
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: OrtBench <models_dir> <out_json> [warmup=5] [runs=20]");
            System.exit(1);
        }
        File modelsDir = new File(args[0]);
        File outJson = new File(args[1]);
        int warmup = args.length >= 3 ? Integer.parseInt(args[2]) : 5;
        int runs = args.length >= 4 ? Integer.parseInt(args[3]) : 20;

        File[] files = modelsDir.listFiles((d, name) -> name.endsWith(".onnx"));
        if (files == null || files.length == 0) {
            throw new RuntimeException("No .onnx files found in " + modelsDir);
        }
        Arrays.sort(files, Comparator.comparing(File::getName));

        // Deterministic synthetic input tensor (1, 3, 224, 224) matching ImageNet-normalized distribution
        int nElems = 1 * 3 * 224 * 224;
        float[] inputData = new float[nElems];
        Random rng = new Random(42);
        for (int i = 0; i < nElems; i++) {
            inputData[i] = (float) rng.nextGaussian();
        }
        long[] shape = new long[]{1, 3, 224, 224};

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        StringBuilder sb = new StringBuilder();
        sb.append("[\n");
        boolean firstRow = true;

        int[] threadCounts = new int[]{1, 4};
        for (File f : files) {
            String fname = f.getName();
            String stem = fname.substring(0, fname.length() - 5);
            String precision = stem.endsWith("_int8") ? "INT8" : "FP32";
            String backbone = stem.replace("_int8", "").replace("_fp32", "");
            double sizeMb = f.length() / (1024.0 * 1024.0);

            for (int nThreads : threadCounts) {
                System.out.printf(Locale.US, "Benchmarking %-32s (%6.2f MB) | %dT ... ", fname, sizeMb, nThreads);
                System.out.flush();
                try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                    opts.setIntraOpNumThreads(nThreads);
                    opts.setInterOpNumThreads(1);
                    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

                    try (OrtSession sess = env.createSession(f.getAbsolutePath(), opts)) {
                        String inpName = sess.getInputNames().iterator().next();
                        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape)) {
                            Map<String, OnnxTensor> feed = Collections.singletonMap(inpName, tensor);

                            // Warmup
                            boolean finiteOk = true;
                            for (int w = 0; w < warmup; w++) {
                                try (OrtSession.Result r = sess.run(feed)) {
                                    if (w == 0) {
                                        float[][] out = (float[][]) r.get(0).getValue();
                                        for (float v : out[0]) {
                                            if (!Float.isFinite(v)) finiteOk = false;
                                        }
                                    }
                                }
                            }

                            // Timed runs
                            double[] times = new double[runs];
                            for (int i = 0; i < runs; i++) {
                                long t0 = System.nanoTime();
                                try (OrtSession.Result r = sess.run(feed)) {
                                    // consume result
                                }
                                times[i] = (System.nanoTime() - t0) / 1_000_000.0;
                            }
                            double rssMb = readVmRssMb();
                            Arrays.sort(times);
                            double sum = 0.0;
                            for (double t : times) sum += t;
                            double mean = sum / runs;
                            double sq = 0.0;
                            for (double t : times) sq += (t - mean) * (t - mean);
                            double sd = runs > 1 ? Math.sqrt(sq / (runs - 1)) : 0.0;
                            double med = percentile(times, 50.0);
                            double p95 = percentile(times, 95.0);
                            double fps = 1000.0 / mean;

                            System.out.printf(Locale.US, "%7.2f +/- %5.2f ms (med=%6.2f, p95=%6.2f, %5.2f FPS) | RSS=%6.1f MB | finite=%s%n",
                                    mean, sd, med, p95, fps, rssMb, finiteOk);

                            if (!firstRow) sb.append(",\n");
                            firstRow = false;
                            sb.append(String.format(Locale.US,
                                "  {\"backbone\":\"%s\",\"precision\":\"%s\",\"file\":\"%s\",\"size_mb\":%.2f,\"threads\":%d," +
                                "\"warmup\":%d,\"runs\":%d,\"mean_ms\":%.2f,\"sd_ms\":%.2f,\"median_ms\":%.2f,\"p95_ms\":%.2f," +
                                "\"min_ms\":%.2f,\"fps\":%.2f,\"rss_mb\":%.1f,\"finite_ok\":%s}",
                                backbone, precision, fname, sizeMb, nThreads, warmup, runs,
                                mean, sd, med, p95, times[0], fps, rssMb, finiteOk));
                        }
                    }
                } catch (Throwable ex) {
                    System.out.println("FAILED: " + ex.getMessage());
                    if (!firstRow) sb.append(",\n");
                    firstRow = false;
                    sb.append(String.format(Locale.US,
                        "  {\"backbone\":\"%s\",\"precision\":\"%s\",\"file\":\"%s\",\"size_mb\":%.2f,\"threads\":%d,\"error\":\"%s\"}",
                        backbone, precision, fname, sizeMb, nThreads, String.valueOf(ex.getMessage()).replace("\"", "'")));
                }
                System.gc();
            }
        }
        sb.append("\n]\n");
        try (FileWriter fw = new FileWriter(outJson)) {
            fw.write(sb.toString());
        }
        System.out.println("WROTE: " + outJson.getAbsolutePath());
    }
}
