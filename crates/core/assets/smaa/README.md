# SMAA lookup tables

- `area.bin` — the area texture, 160 x 560 RG8, rows top first.
- `search.bin` — the search texture, 64 x 16 R8, rows top first.

Both are the tables of [SMAA](https://github.com/iryoku/smaa) (Jimenez et
al.), converted byte for byte from its `Textures/AreaTex.h` and
`Textures/SearchTex.h`, under the MIT licence in `LICENSE.txt`. The deferred
path's SMAA S2x (`gfx::vulkan::smaa`) embeds them and uploads them on the first
frame that uses them.
