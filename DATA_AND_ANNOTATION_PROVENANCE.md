# Dataset, Acquisition, EXIF & Annotation Provenance Record

## 1. Public Datasets Used (Original Source Links & DOIs)
- **Primary 7-Class Archive (`Primary-12,349`):** Ahmad, M. H. (2025). *Multifaceted Rose Leaf Disease Dataset for AI-Driven Plant Pathology (Version 3)*. Mendeley Data. DOI: `10.17632/8jtfk9szbg.3`.
  - Raw files decoded: `13,305` valid RGB images + `1` corrupt unreadable file skipped (`13,306` raw entries).
  - Exact SHA-256 deduplication: `886` exact duplicate groups (`956` excess copies removed) -> **`12,349` canonical unique images**.
  - Perceptual hash clustering (`64-bit DCT pHash, dH <= 2`) on canonical `12,349` images: **`11,394` atomic clusters** (`10,907` singletons + **`487` multi-image clusters** containing `1,442` images, merging `955` excess images; `12,349 - 955 = 11,394`), including **`105` canonical mixed-label clusters** (`352` images, `2.85%` of canonical set: `81` train / `11` valid / `13` test).
  - Note on initial pre-dedup audit count: Running pHash union-find on the `13,305` raw pre-SHA images yielded `1,235` multi-image clusters (`109` mixed-label) because `886` SHA-256 exact-duplicate groups were still present prior to SHA-256 pruning.
  - Stratified cluster-grouped 70/15/15 split: `8,640` train (`7,978` clusters) / `1,856` valid (`1,710` clusters) / `1,853` test (`1,706` clusters); `0` cross-split SHA-256 or cluster overlap; minimum cross-split pHash distance `dH = 4`.
- **External Benchmark `Ext-M1`:** Rahat, S. M., Ahmed, S. S., & Mojumdar, M. U. (2024). *Rose Leaf Disease Detection Dataset*. Mendeley Data. DOI: `10.17632/sfxcjwf6cb.1`. (`2,224` mapped -> `1,116` near-pHash primary overlaps removed -> `1,108` strictly unseen leaves across 3 classes).
- **External Benchmark `Ext-M2` (`RoseLeafSet` v3):** Jinia, J. T., Rahman, M. S., Mojumdar, M. U., & Bijoy, M. H. I. (2025). *RoseLeafSet (Version 3)*. Mendeley Data. DOI: `10.17632/9g668bfhy5.3`. (`Original`: `2,782/2,789` overlapped primary; `Processed` white-backdrop: `2,782` unique leaves).
- **External Benchmark `Ext-C2`:** Hojayfa, S. S., Islam, J., & Mojumdar, M. U. (2024). *Disease Detection in Rose Leaves*. Mendeley Data. DOI: `10.17632/c2hvz3t6t9.1`.
  - Raw mapped: `3,192` -> minus `35` raw exact SHA-256 duplicates = `3,157` pre-compositing -> minus `16` exact duplicates revealed after RGBA-to-white-background compositing = **`3,141` canonical post-compositing unique leaves** (`3,049` pHash clusters; `0` overlap with primary `8jtfk9szbg.3`).
  - Cluster-grouped split: `2,197` strictly unseen test (70%) / `315` validation (10%) / `629` adaptation pool (20%, nested `5% c 10% c 20%`), minimum adapt-to-test pHash distance `dH = 4`.

---

## 2. Self-Collected Outdoor Field Cohort (`Ext-284`)
Complete per-image EXIF records (with GPS rounded to 0.1 degree for site privacy protection) are archived in `ext284/ext284_full_exif_metadata.csv` and summarized in `ext284/ext284_metadata_audit.json`. Because the 284 raw 12-MP JPEGs total ~813 MB, they are archived in external storage and omitted from Git tracking to keep the repository lightweight.

- **Total Images:** `284` handheld natural-daylight RGB photographs across `5` rose leaf categories (`12` Black Spot, `108` Downy Mildew, `110` Fresh Leaf, `35` Insect Hole, `19` Powdery Mildew). Rose Mosaic (`0`) and Rose Rust (`0`) were not observed during the field collection sessions and are explicitly excluded from external generalization claims.
- **Geographic Region:** Outdoor nursery and garden rose beds in Dhaka Division, Bangladesh (central coordinates near `23.9 N, 90.3 E`; GPS tags present on all `249` Xiaomi images and stripped on all `35` iPhone images).
- **Acquisition Sessions & Devices:**
  - **Session 1 (March 30, 2026, `12:21-13:05` BST):** **Xiaomi Civi 4 Pro** -- `249` images (`3072x4096` portrait [239] and `4096x3072` landscape [10]; aperture `f/1.63`; focal length `5.84 mm`, `50 mm` equiv. [229] and `25 mm` equiv. [20]; ISO `50-80`; exposure `1/2800 s - 1/115 s`; flash disabled on all frames). Breakdown: `12` Black Spot, `81` Downy Mildew, `102` Fresh Leaf, `35` Insect Hole, `19` Powdery Mildew.
  - **Session 2 (March 31, 2026, `13:59-14:09` BST):** **Apple iPhone 14 Pro** -- `35` images (`3024x4032` portrait; aperture `f/1.78`; focal length `6.86 mm`, `78 mm` equiv.; ISO `40-64`; flash disabled on all frames). Breakdown: `27` Downy Mildew, `8` Fresh Leaf.
- **Environmental Conditions & Capture Protocol:** Midday natural outdoor sunlight with variable foliage shadows, non-uniform soil/canopy backgrounds, handheld framing at ~`20-40 cm` leaf distance without artificial backdrops or flash illumination.
- **Labeling & Verification Procedure:** Images were initially labeled by the student authors using standard rose pathology visual symptom references (lesion color, margin morphology, powdery/downy mycelial texture, and physical leaf perforations) and subsequently reviewed and cross-checked by the academic research supervisor. **Limitation:** No independent certified plant pathologist or laboratory culture/PCR assay verified the field labels; this is explicitly reported as a methodological limitation in the FYDP report.
