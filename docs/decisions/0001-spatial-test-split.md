# Score models on a spatial test split

Status: accepted. Date: 2026-12-30.

## Context and problem statement

Neighboring map tiles look alike, so a random holdout scores a model on near copies of its
training tiles. On drone imagery, random holdouts scored CNNs 15 to 28% higher than holding out
whole orthoimages, more so with fewer images
([Kattenborn et al. 2022](https://doi.org/10.1016/j.ophoto.2022.100018)). fAIr shows each model's
test score to its users, so every merged model needs a test split kept apart from training.

## Considered options

- A random split of chips.
- The [TorchGeo splitting functions](https://docs.torchgeo.org/en/stable/api/datasets.html)
  (`random_grid_cell_assignment`, `roi_split`): they assign whole cells or areas, and take neither
  a gap nor label classes.
- Grouped or buffered folds: scikit-learn's
  [`StratifiedGroupKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
  takes one class per sample, and a chip holds several; [blockCV](https://doi.org/10.1111/2041-210X.13107)
  is an R package and [Museo ToolBox](https://doi.org/10.21105/joss.01978) works on rasters, and
  neither takes map tiles.
- Distance-matched folds ([kNNDM, Linnenbrink et al. 2024](https://doi.org/10.5194/gmd-17-5897-2024)):
  they match the distance from test to training to the distance from the prediction area to
  training. They need the prediction area, as points or a polygon, and where a fine-tune will be
  used isn't recorded when it is trained.
- One shared function in fair-py-ops, the `fair` package in this repository, that every model calls.

## Decision outcome

Chosen option: one shared function,
[`fair.stac.splits.spatial_split`](https://github.com/hotosm/fAIr-models/blob/develop/fair/stac/splits.py),
because scoring needs a gap around test and classes balanced across the splits. Every trainable
model splits spatially with a gap around test and scores its test split; `spatial_split` is the
shared helper for this, and a split of the model's own with the same separation also works. The split is recorded in
the local model's `fair:split` and published as its `splits` asset. A fine-tune is expected to
predict on the unlabelled ground around its training tiles, and the default scores test chips at
least one gap from training, about 76 m at the equator from zoom 19 up; how well that matches real
prediction distances isn't measured.

The default split, `spatial_split(chips, 0.2, 0.1, 42, labels=...)`, of nine Open Mapping Guru
datasets: test is yellow, validation blue, train red, and hatched tiles (white on the two largest
maps) are left out; labels are drawn in black. Select a map to enlarge it. Imagery is tinted, from
OpenAerialMap, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Labels: ©
[OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
[ODbL](https://opendatacommons.org/licenses/odbl/), except seagrass.

=== "Roads, Stellenbosch"

    [![Drone imagery with roads drawn in black and tiles tinted red, blue and yellow, hatched around the yellow blocks](images/spatial-split-roads-stellenbosch.webp)](images/spatial-split-roads-stellenbosch.webp)

    443 roads over 323 chips at zoom 19 in Kayamandi, Stellenbosch, South Africa. Roads that reach into test widen the left-out band to 35% of the chips. Imagery: [Integrated Aerial Systems](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6939920491e1cc75b4a05d2b).

=== "Roofs, Stellenbosch"

    [![Drone imagery with dense building outlines and tiles tinted red, blue and yellow](images/spatial-split-roofs-stellenbosch.webp)](images/spatial-split-roofs-stellenbosch.webp)

    17,540 buildings over the same 323 chips, 17,529 of them in five roof-material classes; the chart below shows how each class spreads. Imagery: [Integrated Aerial Systems](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6939920491e1cc75b4a05d2b).

=== "Road surface, Nairobi"

    [![Drone imagery with roads drawn in black and tiles tinted red, blue and yellow](images/spatial-split-road-surface-nairobi.webp)](images/spatial-split-road-surface-nairobi.webp)

    457 roads grouped as paved (142) and unpaved (315) over 415 chips at zoom 19 in Dandora, Nairobi, Kenya. Imagery: [HOT](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/69ed86c445781de300a01c0e).

=== "Buildings, Nairobi"

    [![Drone imagery with dense building outlines and tiles tinted red, blue and yellow](images/spatial-split-buildings-nairobi.webp)](images/spatial-split-buildings-nairobi.webp)

    14,098 buildings over the same 415 chips. Imagery: [HOT](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/69ed86c445781de300a01c0e).

=== "Buildings, Payatas"

    [![Drone imagery of a narrow strip with building outlines and tiles tinted red, blue and yellow](images/spatial-split-buildings-payatas.webp)](images/spatial-split-buildings-payatas.webp)

    5,096 buildings over 262 chips at zoom 19 in Payatas, Quezon City, Philippines. Imagery: [Help.NGO and ADMU](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6a683716a82ed85eb6b34e50).

=== "Pools, Sanur"

    [![A long strip of drone imagery with pools drawn as black dots and tiles tinted red, blue and yellow](images/spatial-split-pools-sanur.webp){ width="420" }](images/spatial-split-pools-sanur.webp)

    1,621 swimming pools over 897 chips at zoom 19 in Sanur, Bali, Indonesia. Imagery: [BPBD](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6a6a4bbd7db1a530ba4f5bed).

=== "Power poles, Sanur"

    [![A long strip of drone imagery with black points for poles and tiles tinted red, blue and yellow, white around the yellow blocks](images/spatial-split-power-poles-sanur.webp){ width="420" }](images/spatial-split-power-poles-sanur.webp)

    593 power poles, as points, over 3,791 chips at zoom 20, where blocks are 8 tiles and the gap 2; most chips are empty. Imagery: [BPBD](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6a6a4bbd7db1a530ba4f5bed).

=== "Seagrass, Timor-Leste"

    [![Drone imagery of a coast, mostly hatched, with yellow patches at the lower left, a blue band along the top and a red band on the right](images/spatial-split-seagrass-timor-leste.webp)](images/spatial-split-seagrass-timor-leste.webp)

    6,379 seagrass areas over 1,154 chips at zoom 23 in Hera, Dili municipality, Timor-Leste. On a site about 160 m across the default blocks halve from 64 to 16 tiles, and the gap is 16 tiles (76 m), so 55% of the chips are left out. `block_size=16, gap_tiles=4` leaves out 12%, though seagrass label counts are still alike 4 tiles apart (Moran's I 0.44; 0.21 at 8). Imagery: [Konservasaun Flora no Fauna](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6a029e0cef395bce007be62b). Labels: HOT OSM Sandbox.

=== "Buildings, Freetown"

    [![A city-wide drone mosaic tinted red with many small blue and yellow blocks, white around the yellow ones](images/spatial-split-buildings-freetown.webp)](images/spatial-split-buildings-freetown.webp)

    216,946 buildings over 12,142 chips at zoom 19 in Freetown, Sierra Leone; white around a yellow block is the left-out gap, and other white inside the mosaic is ground without chips. The split takes about 30 seconds. Imagery: [DroneTM](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/69075f1de47603686de24fe8).

| Rule                                                                                                                                                                                                                   | Reason                                                                                                                                                                                                                          |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Whole blocks go to test, then to validation. Unset, a block is about 300 m wide at the equator: 4 x 4 tiles at zoom 19, 8 x 8 at zoom 20, and 1 tile from zoom 17 down                                                 | Neighboring tiles stay in one split ([Roberts et al. 2017](https://doi.org/10.1111/ecog.02881)); for buildings and roads Moran's I falls to 0.05 to 0.15 at 4 tiles (the Moran's I table below)                                 |
| Tiles within the gap around test are left out: 1 tile at zoom 19 and below, 2 at zoom 20, which is about 76 m at the equator from zoom 19 up                                                                           | Test isn't next to training or validation tiles, as with the buffering in [blockCV](https://doi.org/10.1111/2041-210X.13107); the gap is shorter than the distance at which Moran's I falls near 0, to limit the chips left out |
| Chips outside test that touch a label reaching into test are left out                                                                                                                                                  | A road or building is never in test and in another split                                                                                                                                                                        |
| Each class's share of labels in test and validation is about that split's share of the chips kept                                                                                                                      | Stratifying makes rare classes more likely to reach test and validation ([Sechidis et al. 2011](https://doi.org/10.1007/978-3-642-23808-6_10))                                                                                  |
| 10 seeds are tried. Of the splits within 0.01 of the best class balance, the one with the most training chips is kept, and its seed is recorded                                                                        | The choice never looks at a score, though it prefers test blocks that cost fewer gap chips, such as those on the imagery edge; the recorded seed with `tries=1` rebuilds the split                                              |
| From zoom 19 up, a block under 4 chips is never taken for test or validation; a group of touching test chips under 4 returns to the pool, and such a validation group joins train. Below zoom 19 the minimum is 1 chip | A small test piece costs more chips in its gap than it tests; below zoom 19 one chip is about 150 m wide                                                                                                                        |
| The dataset is refused when test holds under half its ratio of the chips or of the label-chip pairs, validation under half its ratio, or train under half of the chips kept                                            | A score on a handful of chips or labels isn't reliable, and validation picks the checkpoint                                                                                                                                     |

Blocks halve while a split is under its floor or test would hold over twice its ratio, so on a
small dataset neighboring tiles can sit in different splits; the gap still separates test. The
floors are relative: a 25-chip dataset is scored on one 2 x 2 block.

[![Range over 30 seeds of each roof class's share of labels in test and validation minus that split's share of chips: the default, stratified with one try, and not stratified](images/spatial-split-stratification.webp)](images/spatial-split-stratification.webp)

The Stellenbosch roof materials split with 30 seeds (0, 10, ..., 290, so the default's 10 tries
don't overlap), validation 0.2 and test 0.1. Each bar spans a class's share of labels in the
split minus the split's share of the chips kept, over the 30 seeds; 0 is balanced and circles mark
the median. In test, not stratified, a class was off by up to 46 points (nylon or paper); with
the default, by at most 13 (nylon or paper again). The balance is approximate: with test about 13%
of the chips, a class 12 points under its share has about 1% of its labels in test.

Moran's I measures how alike neighbors are: 1 when neighbors match, near 0 when they are
unrelated. The table gives it for the label count per chip, which stands in for how alike the
imagery looks, over pairs of chips that many tiles apart in any direction, on
[Open Mapping Guru datasets](https://huggingface.co/datasets/hotosm/fAIr-guru-stac). A tile is
about 76 m at zoom 19; trees are at zoom 20, about 38 m:

| Dataset                | 1 tile | 2    | 3    | 4    | 5     |
| ---------------------- | ------ | ---- | ---- | ---- | ----- |
| Buildings, Nairobi     | 0.52   | 0.24 | 0.12 | 0.07 | 0.06  |
| Buildings, Mtandire    | 0.52   | 0.26 | 0.12 | 0.05 | -0.01 |
| Buildings, Sanur       | 0.64   | 0.43 | 0.26 | 0.15 | 0.11  |
| Roads, Stellenbosch    | 0.54   | 0.41 | 0.24 | 0.11 | 0.02  |
| Roof material, Monkayo | 0.61   | 0.41 | 0.29 | 0.19 | 0.12  |
| Swimming pools, Sanur  | 0.42   | 0.26 | 0.19 | 0.15 | 0.12  |
| Trees, Monkayo         | 0.58   | 0.40 | 0.30 | 0.24 | 0.19  |

At zoom 19 the default gap removes direct neighbors (I 0.42 to 0.64); test chips at the edge, 12
of the 16 in a full block, are still two tiles from training (I 0.24 to 0.43), so the score can still be optimistic;
by how much isn't measured here. A two-tile gap left out another 4 to 15
percentage points of chips on four of five zoom-19 Guru datasets (Nairobi buildings, Mtandire road
surface, Monkayo roofs, Sanur pools); on Stellenbosch roads it picked a different seed and left
out 3 points fewer. A model whose label counts stay correlated further out, such as trees (0.19 at
five tiles), can raise `gap_tiles`.

A model that passes `block_size` keeps that many tiles at every zoom. A site
under about 300 m across, such as the seagrass example, should set `block_size` and `gap_tiles`
itself, from where its Moran's I falls.

### Spread of the score

A score from a few test blocks moves with the blocks in it. Each model logs a 95% interval for its
test metrics and for their change from the base model. Test blocks in neighboring grid cells,
corners included, are alike, so they form one group. The split is scored again without each group
in turn, and the spread of those scores around the whole-split score gives a standard error. The
interval is the score plus or minus that error times the t quantile with one degree of freedom
fewer than groups. This is the cluster jackknife that
[MacKinnon, Nielsen and Webb 2023](https://doi.org/10.1016/j.jeconom.2022.04.001) recommend with
that t quantile for regression estimates; they find it can still be too narrow when groups are few
or one group is much larger than the others. A percentile bootstrap is too narrow in small samples
([Hesterberg 2015](https://doi.org/10.1080/00031305.2015.1089789)), and a test split often holds
only a few groups. On 2 or 3 groups the t quantile is 12.7 or 4.3, so the interval can reach below
0 or above 1. With 1 group, or when the whole split or the split without one group can't be
scored, `metrics` and `change` are empty. Groups that don't touch are treated as independent,
which holds less well when blocks have halved or `block_size` is small; the interval can then be
too narrow. Promotion publishes the result as `fair:metrics_interval`, with the number of blocks
and groups.

The default Nairobi buildings test split has 48 chips in 4 blocks (16, 8, 8, 16); the two 8-chip
blocks touch, so there are 3 groups. Scored on these 48 chips, the
[`unet_effb4_buildings`](https://github.com/hotosm/fAIr-models/tree/develop/models/unet_effb4_buildings)
base model gives instance F1 0.43 (0.21 to 0.65) and pixel IoU 0.70 (0.57 to 0.84). A percentile
bootstrap of the 3 groups gives 0.34 to 0.52 for F1.

A change whose interval holds 0 can't be told from 0 on these blocks. The interval covers the
choice of test blocks only; another training seed or split can move the score further.

### Consequences

- A contributor can call one function in `split_dataset`, and can change its defaults; see
  [Contributing a model](../contributing/model.md#split-so-test-sits-apart-from-training).
- The gap and the label rule leave chips out: 7 to 35% in the examples above, most where roads
  reach into test, and 55% on the small zoom-23 seagrass site.
- The score is for the rest of the same area and imagery. It isn't the accuracy of a map, which
  needs a probability sample of the mapped area
  ([Wadoux et al. 2021](https://doi.org/10.1016/j.ecolmodel.2021.109692)), and it says less
  about another scene (Kattenborn et al. 2022).
- Validation doesn't get a gap, and train and validation can share a label, so validation scores
  lean optimistic, and the checkpoint and cutoff they pick lean toward ground near training tiles.

### Testing on a new area

A base model is used on new cities and new imagery, and a score for that needs whole held-out
areas or whole scenes (Kattenborn et al. 2022). A spatial test should be as far from training as
the places the model predicts (Linnenbrink et al. 2024;
[Milà et al. 2022](https://doi.org/10.1111/2041-210X.13851)). `spatial_split` doesn't make such
a split; a base model trained on several projects can hold out whole projects as its test split.

[![The Freetown mosaic with its south-eastern end in yellow, the band next to it in blue and the rest in red](images/spatial-split-region-freetown.webp){ width="520" }](images/spatial-split-region-freetown.webp)

The Freetown buildings with test as the south-eastern 10% of chips, validation as the next 20%,
and the same gap and label rule; the white line is the left-out gap. One boundary leaves out 64
chips, against 1,227 for the default blocks, but the score comes from one area, and a rare class
can miss test entirely.
