Real OpenEarthMap imagery and land-cover labels from adjacent scenes
`chiangmai_3.tif`, `chiangmai_2.tif`, and `chiangmai_1.tif`.

Attribution: UR Field Lab Chiang Mai and the OpenEarthMap project contributors,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original source attribution](https://open-earth-map.org/attribution.html).

The approximately 0.30 m imagery is reprojected to a 23 x 7 grid of zoom-20 Web
Mercator tiles, using bilinear resampling and JPEG quality 85. This oversamples
the source; it does not create additional detail. Labels use nearest-neighbor
resampling and the model's existing OEM class mapping. Source ownership and
polygonization retain source-scene boundaries. Source checksums and the grid
are recorded in provenance.json; scripts/build_sample.py reproduces the sample.

These source scenes were used in OEM pretraining. This sample checks the
pipeline and its spatial test gap; independent performance and fine-tuning
improvement require an area outside the base model's training geography.
No private Nepal imagery or annotations are included.
