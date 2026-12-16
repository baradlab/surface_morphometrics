# Morphometrics Quantifications Documentation

Every column of the per-triangle CSVs (`*.AVV_rh<radius_hit>.csv`), by its exact name (column names are case-sensitive).

**Units.** Lengths and distances are in nm and areas in nm², unless the surfaces were generated with `surface_generation: angstroms: true`, which keeps Å (and Å²) throughout. Curvatures (`kappa_1`, `kappa_2`, `min_curvature`, `max_curvature`, `mean_curvature`, `mean_curvature_VV`, `curvedness_VV`) are in 1/nm and Gaussian curvatures (`gauss_curvature`, `gauss_curvature_VV`) in 1/nm² (1/Å and 1/Å² with `angstroms: true`). `shape_index_VV` and `shape_index_cat` are unitless; angles are in degrees.

---

### `index`
- **Type:** Integer  
- **Description:**  
  An identifier for each triangle in the mesh. Serves as the primary key for a given surface and is used to cross-reference data (e.g., in the `[label]_neighbor_index` column). The index is set when pycurv is run; any filtering afterward (such as patch extraction or edge filtering) does not reindex.

---

### `area`
- **Type:** Float  
- **Description:**  
  The surface area of the individual triangle. Important for quantitative analysis, as it allows for area-weighted statistical calculations (e.g., histograms). By weighting metrics by triangle area, larger membrane regions contribute proportionally more to overall statistics, providing a more accurate representation of the surface's properties.

---

> **Curvature signs depend on which way the normals point.** pycurv's normals inherit
> an arbitrary direction from meshing, so the sign of `mean_curvature*`, `kappa_1`/`kappa_2`,
> `min`/`max_curvature`, `shape_index*` and the bilayer `offset` is only comparable between
> surfaces after `morphometrics flip_normals` ([normals.md](normals.md)). The
> descriptions below assume **outward** normals, pycurv's convention: a convex bump has
> negative mean curvature and a negative shape index. `curvedness_VV` and
> `gauss_curvature*` do not depend on the normal.

### `min_curvature`
- **Type:** Float  
- **Description:**  
  The smaller (more negative) principal curvature at each point; signed. Swaps with
  `max_curvature` and changes sign when the normal is flipped.

---

### `max_curvature`
- **Type:** Float  
- **Description:**  
  The larger principal curvature at each point; signed (see `min_curvature`).

---

### `gauss_curvature`
- **Type:** Float  
- **Description:**  
  The Gaussian curvature measured at each point on the surface, prior to vector voting. Calculated as the product of the two principal curvatures at that point. **Note:** Use `gauss_curvature_VV` instead for analysis, as it provides more robust measurements.

---

### `mean_curvature`
- **Type:** Float  
- **Description:**  
  The mean curvature value computed at each point on the surface, before any vector voting or smoothing operations. Mean curvature is calculated as the average of the curvatures in all directions at a point. **Note:** Use `mean_curvature_VV` instead for analysis, as it provides more robust measurements.

---

### `kappa_1`
- **Type:** Float  
- **Description:**  
  The first principal curvature value at each point on the surface.

---

### `kappa_2`
- **Type:** Float  
- **Description:**  
  The second principal curvature value at each point on the surface.

---

### `gauss_curvature_VV`
- **Type:** Float  
- **Description:**  
  **PREFERRED VERSION** - The Gaussian curvature, calculated as the product of the two principal curvatures (`kappa_1 * kappa_2`) after vector voting. The sign indicates local surface shape:
  - **Positive (> 0):** Surface is elliptical or "bowl-shaped"
  - **Negative (< 0):** Surface is hyperbolic or "saddle-shaped"
  - **Zero (= 0):** Surface is flat in at least one direction

---

### `mean_curvature_VV`
- **Type:** Float  
- **Description:**  
  **PREFERRED VERSION** - The mean curvature, calculated as the average of the two principal curvatures: (`kappa_1 + kappa_2`) / 2 after vector voting. Describes the average bending of the surface at a specific point:
  - **Positive (> 0):** The surface is, on average, curving inwards (concave), with outward normals
  - **Negative (< 0):** The surface is, on average, curving outwards (convex), with outward normals
  - **Zero (= 0):** The surface is a minimal surface

---

### `orientation_class`
- **Description:**  
  A classification for each triangle describing the consistency of normal vectors within its local geodesic neighborhood. Controlled by the epsilon and eta parameters in pycurv functions, which set thresholds for the classes.
- **Classes:**
  - **Class 1 (Preferred Orientation):** Neighboring triangle normals are highly consistent and point in a similar direction, indicating a smooth, well-defined surface patch. Most triangles on a quality mesh belong to this class.
  - **Class 2 (Crease Junction):** Neighboring normals are aligned along a line or "crease," indicating a sharp edge or fold.
  - **Class 3 (No Preferred Orientation):** Neighboring normals are inconsistent and point in random directions, indicating high, complex curvature, noise, or mesh artifact.

---

### `shape_index_VV`
- **Description:**  
  **PREFERRED VERSION** - A continuous value ranging from -1 to +1 that describes the local shape of the surface at each triangle, derived from principal curvatures (`kappa_1` and `kappa_2`) after vector voting.
- **Values** (with outward normals; every sign reverses if the normals point inward):
  - **-1.0:** Spherical Cap (a perfectly convex bump)
  - **-0.75:** Dome
  - **-0.5:** Ridge (convex cylinder)
  - **-0.25:** Saddle Ridge
  - **0.0:** Saddle (a perfect saddle shape, where `kappa_1 = -kappa_2`)
  - **+0.25:** Saddle Rut
  - **+0.5:** Rut (concave cylinder)
  - **+0.75:** Trough
  - **+1.0:** Spherical Cup (a perfectly concave pit)

---

### `curvedness_VV`
- **Type:** Float  
- **Description:**  
  **PREFERRED VERSION** - A measure of the overall magnitude of curvature at a given point on the surface, calculated as `sqrt((kappa_1^2 + kappa_2^2) / 2)` after vector voting. Always non-negative.

---

### `shape_index_cat`
- **Description:**  
  A numerical property that categorizes the continuous `shape_index_VV` value into one of nine shape classes, storing a single representative float value for each class. Based on the preferred vector-voted shape index.
- **Values** (with outward normals; every sign reverses if the normals point inward):
  - **-1.0:** Spherical Cap (a perfectly convex bump)
  - **-0.75:** Dome
  - **-0.5:** Ridge (convex cylinder)
  - **-0.25:** Saddle Ridge
  - **0.0:** Saddle (a perfect saddle shape, where `kappa_1 = -kappa_2`)
  - **+0.25:** Saddle Rut
  - **+0.5:** Rut (concave cylinder)
  - **+0.75:** Trough
  - **+1.0:** Spherical Cup (a perfectly concave pit)

---

### `verticality`
- **Description:**  
  The angle of the triangle's surface plane relative to the XY plane of the tomogram, ranging from 0° (perfectly horizontal, parallel to XY) to 90° (perfectly vertical, perpendicular to XY). Calculated using the vector-voted normal (`n_v`).

---

### `self_dist_min`
- **Description:**  
  The shortest distance from the center of a triangle to another part of the same surface, measured along the triangle's normal vector. For each triangle, two rays are cast from its center along the normal vector (`n_v`), one in each direction. The first intersection point with the mesh is found in each direction; `self_dist_min` is the shorter of these distances. If no intersection is found, the value is NaN.

---

### `self_id_min`
- **Description:**  
  The index of the triangle on the same surface that was intersected at the distance reported in `self_dist_min`.

---

### `self_dist_far`
- **Description:**  
  The longest distance from the center of a triangle to another part of the same surface, measured along the triangle's normal vector. This value is calculated in the same process as `self_dist_min`.

---

### `self_id_far`
- **Description:**  
  The index of the triangle on the same surface that was intersected at the distance reported in `self_dist_far`.

---

### `CLASS_dist`
- **Description:**  
  The shortest Euclidean distance from a given triangle to the closest triangle that belongs to a different class or category. `[CLASS]` is a placeholder for the name of the other surface being measured against.

---

### `CLASS_neighbor_index`
- **Description:**  
  The index of the nearest triangle on the target surface specified by `[CLASS]`.

---

### `CLASS_orientation`
- **Description:**  
  The relative angle between the normal vector (`n_v`) of a triangle on the current surface and the normal vector of its neighbor on the target surface specified by `[CLASS]`. The angle is calculated as the acute angle, always between 0 and 90 degrees.

---

### `xyz_x`, `xyz_y`, `xyz_z`
- **Description:**  
  The coordinates representing the center of each triangle in the mesh.

---

### `normal_x`, `normal_y`, `normal_z`
- **Description:**  
  The x, y, and z components of the normal vector representing the orientation of the surface at each point, as a unit vector in 3D space.

---

### `n_v_x`, `n_v_y`, `n_v_z`
- **Description:**  
  The x, y, and z components of the voted normal vector for each triangle.

---

### `t_v_x`, `t_v_y`, `t_v_z`
- **Description:**  
  The components of a tangent vector assigned to each vertex of the surface mesh.

---

### `avg_normals_x`, `avg_normals_y`, `avg_normals_z`
- **Description:**  
  The components of the unweighted mean of the voted normals of each triangle's directly connected neighbors (within the vector-voting neighborhood size), normalized to a unit vector. pycurv uses it to flip voted normals that point the wrong way, so that `n_v` is consistently oriented; `n_v` is the normal to use for analysis.

---

### `t_1_x`, `t_1_y`, `t_1_z`
- **Description:**  
  The components of the first principal direction (tangent) vector at each vertex, typically aligned with the direction of maximum curvature on the surface at that point.

---

### `t_2_x`, `t_2_y`, `t_2_z`
- **Description:**  
  The components of the second principal direction (tangent) vector at each vertex, typically perpendicular to the first principal direction.

---

### `average_width`
- **Type:** Float
- **Description:**  
  The bilayer thickness of the whole surface: `measure_thickness` averages the density profiles of every triangle in the surface file and fits that one average profile. The same value is written to every triangle of the surface, so use it as one number per surface, not per triangle. It is NaN when the average profile does not show two resolved leaflets. The same fit seeds the recovery of merged per-triangle profiles (see `bilayer_resolution`).

---

### `thickness`
- **Description:**  
  The per-triangle membrane bilayer thickness (the leaflet-to-leaflet separation), in the surface's distance units. It is measured (by `morphometrics measure_thickness`) by sampling the raw tomogram density along each triangle's normal vector and fitting the two leaflet density peaks with a dual Gaussian; the thickness is the distance between the fitted leaflet centers. Triangles where a bilayer cannot be resolved are reported as NaN. See also `bilayer_resolution`.

  A fit is accepted only if it describes the profile (R² > 0.6, or the recovery checks for merged leaflets) and is physically plausible: the thickness is not within 0.15 nm of the 2 or 7 nm fit limits, the leaflet width is not on its 2.2 nm upper bound (a blurred profile matched with ever-wider leaflets, which reads thick), and both fitted leaflets lie inside the sampled profile. Rejected fits concentrate at mesh edges, where the surface is cut by the lamella, and where the membrane normal lies near the missing wedge, so NaN thickness is more common there.

  A small fraction of accepted fits (about 0.2–0.4% on test data) have a flat-topped profile that fits almost equally well with a different thickness, typically differing by a few tenths of a nm. These are not flagged; they occur in small patches (a few nm across) and lean toward the same edge and missing-wedge regions. Averaging over many triangles makes their effect negligible, but single-triangle values in those regions deserve less trust than the surface average.

---

### `offset`
- **Description:**  
  The signed distance (along the triangle's normal) from the triangle center to the fitted bilayer midplane, from the same `measure_thickness` fit. A nonzero value means the mesh vertex sits slightly off the density-defined membrane center.

---

### `bilayer_resolution`
- **Description:**  
  A per-triangle reliability flag in the range [0, 1] for the reported `thickness`: how clearly the two bilayer leaflets are resolved in the local density profile. A value near 1 means two cleanly separated leaflets; values toward 0 mean the leaflets are merged into a single peak and the thickness was recovered with help from the whole-surface average fit (and tends to read slightly thin). A practical cutoff is 0.5 — values ≥ 0.5 are high-confidence measurements and values below 0.5 are lower-confidence. The exception is a lopsided bilayer, one leaflet much denser than the other (such as a Gram-negative outer membrane): its weaker leaflet is always well below half the stronger one's height, so the cutoff there is about half the whole-surface average's own value (e.g. 0.25 when the average scores 0.5), and the pipeline gates triangles the same way. NaN where no thickness was measured. See also `forced_bilayer_prior`.

---

### `forced_bilayer_prior`
- **Description:**  
  A per-triangle flag (1 or 0) for the reported `thickness`. It is 1 where the thickness was obtained only because `thickness_measurements: force_bilayer_prior` was enabled: the whole-surface average profile did not resolve two leaflets, was fitted as a bilayer anyway, and that forced fit seeded the recovery of this triangle's merged profile. These are the least reliable thickness measurements: with the leaflets merged, the fitted separation trades off against leaflet width, so the value leans on the fit model more than on resolved density, and it shifts with `average_radius` and tomogram resolution. Note that on such data the triangles that *do* resolve strictly are not an unbiased reference either: they are selected for unusually wide leaflet separations and can read thick. Use flagged values for relative comparisons within matched data at most, and check them together with `bilayer_resolution`. It is 0 for every other triangle (including NaN-thickness triangles), and 0 everywhere when the option is off (the default).

---

## Protein-patch and connected-component labels (surface columns)

`morphometrics generate_patches` adds its columns **in place** to the membrane
`.gt`/`.vtp`/`.csv`; `morphometrics label_components` writes separate
`*_components.{gt,vtp,csv}` files; `morphometrics flip_normals` adds `component_number`,
`normals_flipped` and `orientation_locked` in place.
`0` means "not in any patch/component". For the patch columns, `<prefix>` is the configured
`patch_analysis.measurement_prefix` (default `ribo`), so several patch types (e.g. `ribo`,
`atp`) can coexist on one surface without colliding.

### `component_number`
- **Type:** Integer
- **Description:**
  The connected-component label each triangle belongs to, from `morphometrics label_components` or `morphometrics flip_normals` (same numbering: 1 = largest). Each connected component is usually one organelle within the tomogram. Parallels `<prefix>_patch_number`, so the same per-region aggregation (`patch_statistics`) works on it. `0` marks triangles in components dropped as too small (`patch_analysis.min_component_size`).

---

### `normals_flipped`
- **Type:** Integer (0/1)
- **Description:**
  1 where the triangle's normal points the opposite way from pycurv's original output,
  after `morphometrics flip_normals` / `manual_flip`. See [normals.md](normals.md).

---

### `orientation_locked`
- **Type:** Integer (0/1)
- **Description:**
  1 on components whose orientation was set by hand with `morphometrics manual_flip`;
  `flip_normals` leaves them as they are.

---

### `<prefix>_patch_number`
- **Type:** Integer
- **Description:**
  The patch id of each triangle, equal to the **STAR line ID** of the protein particle that patch is centered on (so a patch maps directly back to its particle). A triangle inside more than one patch is assigned to the nearest center. `0` = the triangle is in no patch.

---

### `<prefix>_patch_center`
- **Type:** Integer
- **Description:**
  The patch id, but written **only on the single central triangle** of each patch (the triangle nearest the protein), and `0` everywhere else. Lets you recover each patch's center without a distance search.

---

### `<prefix>_patch_center_distance`
- **Type:** Float
- **Description:**
  The distance from a patch triangle to its patch's central triangle, in the surface's distance units. `NaN` outside any patch.

---

### `<prefix>_protein_distance`
- **Type:** Float
- **Description:**
  The distance from a patch triangle to the protein particle its patch is centered on (the particle's refined coordinate). `NaN` outside any patch. Because the central triangle is the nearest triangle to the protein, the minimum of this column over a patch equals that patch's closest membrane-to-protein distance (reported per-patch as `min_protein_distance`).

---

### `<prefix>_random_patch_number`, `<prefix>_random_patch_center`, `<prefix>_random_patch_center_distance`
- **Type:** Integer / Integer / Float
- **Description:**
  The same three quantities for the **matched random control patches** — patches of the same radius placed at random centers (subject to a minimum spacing), reusing the paired real-patch ids so random patch *i* pairs with real patch *i*. There is no `random_protein_distance`, since random patches are not centered on a protein.

> **Note on headgroup distance:** unlike the columns above, the headgroup distance is a
> per-patch / per-particle quantity measured at the patch's central triangle, not a
> per-triangle surface column. It appears in the annotated STAR and in
> `patch_statistics.csv` (below).

---

## Annotated STAR columns (per particle)

Written by `morphometrics generate_patches` to `<star>_<label>_meshannotated.star` — **one
row per particle** (not per triangle), so protein-side filtering (e.g. selecting
cotranslating ribosomes) can be done in the STAR.

### `patch_id`
- **Type:** Integer
- **Description:** The 1-based row number of the particle in the original STAR file (stable even when a combined STAR is filtered to one tomogram). Matches `<prefix>_patch_number` on the surface.

### `mesh_distance`
- **Type:** Float
- **Description:** The distance from the particle to the nearest membrane triangle center (the particle's distance to the membrane midplane).

### `mesh_neighbor_id`
- **Type:** Integer
- **Description:** The index of that nearest membrane triangle.

### `<prefix>_headgroup_distance`
- **Type:** Float
- **Description:**
  Added only when per-triangle `thickness` is present. The distance from the particle to the **true membrane edge (lipid headgroups)** rather than the bilayer midplane: `mesh_distance − effective_thickness/2`, evaluated at the particle's nearest (patch-center) triangle. The effective thickness is that triangle's own thickness, or — if it is unmeasured — the patch's distance-from-center weighted mean thickness, or `NaN` if the patch has no measured thickness. Can be negative if the protein sits past the headgroup plane.

---

## Per-region statistics columns (`patch_statistics.csv`)

Written by `morphometrics patch_statistics` — **one row per region** (a real patch, a random
control patch, or a connected component), aggregated from the per-triangle surface columns.

### `source`, `region_type`, `region_id`
- **Description:** The surface the region came from; the region kind (`<prefix>_patch`, `<prefix>_random_patch`, or `component` — the measurement prefix is preserved so multiple patch types stay distinct); and the region's integer id.

### `n_triangles`, `total_area`
- **Description:** The number of triangles in the region and their summed area.

### `<property>_mean`, `<property>_median`
- **Description:** The **area-weighted** mean and median of each requested per-triangle property (`patch_analysis.statistics_properties`, e.g. `curvedness_VV`, `thickness`) over the region. Zero/NaN values are dropped per property unless `--keep-zeros` is set.

### `min_protein_distance`
- **Type:** Float
- **Description:** For real patches: the closest approach of the membrane **midplane** to that patch's protein (the minimum of `<prefix>_protein_distance` over the patch, which occurs at the central triangle). `NaN` for random patches and components.

### `headgroup_distance`
- **Type:** Float
- **Description:**
  For real patches, when `thickness` is present: the distance from the protein to the **true membrane edge (headgroups)**, measured at the patch's central triangle — `min_protein_distance − effective_thickness/2`, with the same center → patch-weighted-mean → `NaN` thickness fallback as the STAR column. Computed at the central triangle (rather than min-over-per-triangle-values) so it is always ≤ `min_protein_distance`.
