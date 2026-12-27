# Example photographs

The photos are from COCO val2017. Each image retains its original [Creative Commons Attribution 2.0](https://creativecommons.org/licenses/by/2.0/) license. The comparison figures crop the photos, draw the fitted body over the original view and show the resulting mesh from other angles.

## Han

[Han](https://www.flickr.com/photos/nickwebb/6795644157/) by [Nick J Webb](https://www.flickr.com/photos/nickwebb/). [Photo](han.jpg) · [COCO 785](https://cocodataset.org/#explore?id=785) · [Fitting result](../../docs/media/skier-fit.jpg)

## San Francisco Waypoint 2013

[San Francisco Waypoint 2013](https://www.flickr.com/photos/nanpalmero/8659803549/) by [nan palmero](https://www.flickr.com/photos/nanpalmero/). [Photo](waypoint.jpg) · [COCO 341469](https://cocodataset.org/#explore?id=341469) · [Fitting result](../../docs/media/portrait-fit.jpg)

## Reproduce the fits

With the [photo and head assets](../README.md#optional-expression-and-gaze) installed, run from the repository root.

```bash
python -m examples.fit_image examples/photos/han.jpg --trained \
  --box 281 45 219 347 --head-assets assets/head --output outputs/skier.npz
python -m examples.fit_image examples/photos/waypoint.jpg --trained \
  --box 188 4 220 629 --head-assets assets/head --output outputs/portrait.npz
```

These commands write the mesh and parameters used for each figure. They use the original photo coordinates before cropping. The side views are renders of the same mesh, so they provide no independent depth measurement.
