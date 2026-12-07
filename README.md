# Group Cutter

Non-destructive visual section cuts for selected groups in IngeTrazo.

## Overview

The **Group Cutter** plugin creates visual cut sections (clipping) on selected groups only, without modifying the original geometry or affecting the visibility of unselected objects. It is not a Boolean operation — it is a visualization tool, like IngeTrazo's native **Section Plane** and **Section Box** tools.

This makes it ideal for architecture, engineering, and design workflows where you need multiple section views in the same scene without permanently altering your model.

<img width="827" height="499" alt="cut" src="https://github.com/user-attachments/assets/1d38cb55-94ca-4e93-8942-bf3a5d8922b4" />

## Features

- **Selective cutting:** Only selected groups are processed. All other objects remain untouched and visible.
- **Non-destructive:** Original meshes are preserved. Originals are hidden; a visual proxy is shown.
- **Undoable:** Every operation is one IngeTrazo history step. Press `Ctrl+Z` to restore everything.
- **Two cut types:**
  - **Section Plane:** Infinite cutting plane restricted to selected groups. The width and height fields size only the reference guide.
  - **Section Box:** Finite clipping volume defined by width, depth, and height.
- **Poché faces:** Solid cap faces on cross-sections, using `Manifold.slice()` exact polygons, with per-layer colors.
- **Measured guides:** Wireframe plane or box that matches your cut dimensions, editable and movable in the viewport.
- **Fit to selected groups:** Automatically calculates center and dimensions from selection bounds.
- **Restore from guide:** Re-applies the cut after moving or resizing the guide manually.
- **Reposition guide to source:** Aligns the guide to the current source group bounds after moving geometry.
- **Layer-aware poché colors:** Assigns a different poché color per layer present in your selection.

## Requirements

- IngeTrazo version 0.6.4.2
- Python plugins enabled

## Installation

Copy `group_cutter.py` into your IngeTrazo user plugins folder:

```text
C:\Users\<User>\AppData\Roaming\ingetrazo\plugins\group_cutter.py
```

1. Restart IngeTrazo.
2. Open the **Extensions** menu → **Group Cutter**.

## Usage

1. Select one or more groups in the 3D viewport.
2. Open **Extensions** → **Group Cutter**.
3. Choose the **Cut type**: **Section Plane** or **Section Box**.
4. Adjust the center, dimensions, orientation, and **Flip** option if needed.
5. Click **Fit to selected groups** to automatically calculate the bounds.
6. Toggle **Cap cross-section** if you want solid poché faces.
7. Choose the poché colors per layer, visible in the panel.
8. Click **Apply cut**.
9. It is recommended to use the native **Simplify Mesh** tool to achieve smooth faces.
    
## Restoring and update Originals

- **Reference models:** There is an option to view the reference models so that they can be edited and updated in Restore from guide.
- **Remove cuts:** Button in the panel that deletes all cut proxies and restores the source groups.

## Working with Multiple Cuts

You can create several cut groups in the same scene:

1. Select **Group A** → apply a cut with a **Plane** at `Z = 1.5`.
2. Select **Group B** → apply a cut with a **Box** around B.
3. Select **Group C** → apply a cut with a **Plane** at `X = 2.0`.

Each cut is independent. Use **Remove cuts** individually or globally to restore the clean model. This is especially useful for building section elevations, engineering details, and architectural cut-aways without destroying your base geometry.

## License

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but **WITHOUT ANY WARRANTY**; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.


## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

**Disclaimer:** This plugin is a community extension for IngeTrazo. It uses only the public Python API — `core.history.SnapshotImport`, `core.section`, `core.mesh`, and `tools.base.Tool` — and does not modify the IngeTrazo application binary.
<?xml version="1.0" encoding="UTF-8"?>
