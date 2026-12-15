## Role: Repository Setup & 3D Turbine Blade Coordinate System

### Role Overview
Clone and inspect the AeroTwin repository, then define and document the physical space-time domain for its 3D turbine blade PINN. Derive numeric bounds and dimensions from the repository's CAD geometry or authoritative dataset; do not assume or fabricate blade dimensions.

### Key Responsibilities
- Clone the assigned repository and locate the turbine blade CAD model, mesh, or authoritative geometry data.
- Establish and record the mapping between the source geometry and the model inputs: `x` chordwise, `y` spanwise, `z` thickness-normal, and `t` time. Document any different source-axis convention and its mapping.
- Determine the physical bounds `x_min..x_max`, `y_min..y_max`, and `z_min..z_max` from the geometry, and report the corresponding dimensions `Lx = x_max - x_min`, `Ly = y_max - y_min`, and `Lz = z_max - z_min`.
- Establish the modeled time interval `t_min..t_max` and its units from the simulation or dataset configuration; report its duration `T = t_max - t_min`.
- State units for every axis and dimension, and document the coordinate origin, axis directions, and any transformations or normalization used by the PINN.
- If no authoritative geometry or time-domain source is present, identify the missing inputs and leave numeric bounds unresolved rather than substituting example values.

### Tools and Technologies
- Git and GitHub
- Repository documentation and CAD/mesh inspection tools
- Python and NumPy for checking geometry bounds and preparing coordinate data

### Expected Deliverables
1. A cloned, inspected repository with the geometry/data source identified.
2. A documented `x, y, z, t` convention, including axis meanings, origin, directions, and units.
3. A coordinate-domain table listing minimum, maximum, and dimension/duration for each axis, backed by the source geometry or configuration.
4. A clear list of unresolved bounds and the exact geometry or time-domain inputs needed when source data is missing.

### Project Objective
To give AeroTwin PINN data and training code a consistent, physically grounded 3D blade space-time domain.