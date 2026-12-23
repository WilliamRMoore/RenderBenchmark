# RenderBenchmark Asset Builder

Converts procedural scenes and glTF 2.0 `.zip` archives into flat, 64-byte-aligned `.rbscene` binaries (SoA meshes + precomputed RGBA8 mip chains).

## Usage

```bash
# Built-in procedural test scene (grazing-angle tiled floor + hero boxes)
python3 tools/asset_builder/build_assets.py --mode test --out assets/test_scene.rbscene

# Hero scene (flattens 1,552 nodes & merges 754 meshes into 3 SoA batches)
python3 tools/asset_builder/build_assets.py --mode gltf --input slum_house.zip --out assets/slum_house.rbscene --tex-size 1024
```

## Third-Party Asset Attribution

> This work is based on "Slum house" (https://sketchfab.com/3d-models/slum-house-e902e0af80804d01924387da6af8eecf) by DESIGN BUREAU (https://sketchfab.com/designbureau) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
