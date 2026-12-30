# Bald Tycho

A cosmetic mod for **Poker Night at the Inventory Remastered** on Steam. Tycho loses his hair and keeps his eyebrows.

[Download BaldTycho.zip](https://github.com/AgitationSkeleton/bald_tycho/releases/latest/download/BaldTycho.zip)

![Bald Tycho asking about a raise](screenshots/tycho.jpg)

## Install

1. Close the game and extract **BaldTycho.zip**.
2. In Steam, right-click the game and choose **Manage > Browse local files**.
3. Drag the extracted **Archives** folder into the folder containing **CelebrityPoker.exe**. Merge the folders if prompted.
4. Start the game. No mod loader is required.

To uninstall, remove only these two files from the game's Archives folder.

- `CP_pc_BaldTycho.ttarch2`
- `_resdesc_50_BaldTycho.lua`

![Tycho at the poker table with Max, Strong Bad and the Heavy](screenshots/table.jpg)

## Mesh tools

The original hair forms part of the head. The mod reshapes that surface into a scalp, smooths the old sideburn seams and uses the skin material. A small cheek mark can still appear at some angles.

The Python tools are optional. To reproduce the edit from a separate copy of the original version 55 head mesh, run these commands from the repository root.

```sh
python -m pip install numpy pillow
python tools/make_bald.py sk20_tycho_head.d3dmesh bald.d3dmesh
python tools/render.py bald.d3dmesh preview.png --views side2,front,back
python tools/package.py BaldTycho.zip bald.d3dmesh
```

The preview shows geometry without the in-game shader. To package the included mod unchanged, omit the final mesh argument. The packager reuses the included single-mesh archive and descriptor.

This is an unofficial fan mod. The game is required.
