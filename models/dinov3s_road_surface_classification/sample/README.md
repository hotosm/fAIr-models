# Sample dataset

The imagery is the OpenAerialMap scene "Freetown Urban with Sensitive Areas Blurred" (DroneTM UAV survey, image
`690585b76415e43597ffd7ea`) in Freetown, Sierra Leone, cut to an 8 × 8 block of zoom-20 tiles in `image.tif`.

The labels in `labels.parquet` are nine OpenStreetMap roads in that block whose `surface` tag maps to one of the two
classes (five `asphalt`, four `unpaved`), with their OSM tags attached. They are licensed under ODbL-1.0.
