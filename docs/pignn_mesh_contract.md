# Mesh-general scalar PIGNN contract

`models/general_gnn.py` provides local messages, residual updates, LayerNorm,
optional per-graph global mean exchange and coordinate-conditioned decoding.
`general_local` and `general_global` are ablation candidates; neither replaces
the historically qualified `global_square` baseline. Scalar and vector output
shapes are supported by the architecture. The PDE objective remains scalar;
vector heads do not implement incompressible fluid mechanics.

The boundary interface is a nodal mask plus prescribed values of matching
shape. It permits non-affine functions and tagged exterior components without
a square envelope. Exactness refers to P1 prescribed nodal values, not exact
representation of curved geometry or arbitrary continuous boundary traces.

`io/mesh_import.py` accepts schema-1 JSON containing `artifact=triangular_mesh`,
`nodes`, `triangles`, `boundary_edges`, `boundary_tags`, and optional integer
`material_regions`. The importer also accepts ASCII Gmsh 2.2 with linear line,
triangle and point records, arbitrary positive IDs and physical boundary names.
The format was checked against the [Gmsh reference manual](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format-version-2-_0028Legacy_0029).
No Gmsh runtime or mesh library dependency is required.

The importer rejects unsupported versions, binary/higher-order/3D elements,
missing exterior tags, unused/invalid vertices, degenerate triangles, inconsistent
orientation and invalid topology. `--orient` explicitly flips clockwise cells.
Quality checks support a connected planar domain with one exterior cycle and
multiple holes. They are topology/area checks, not a certified global triangle
overlap detector; arbitrary adversarial geometry is not qualified. Material IDs
are retained, but piecewise material-interface quadrature is not implemented.
Pure Neumann problems and disconnected mesh import remain unsupported.

```bash
.fenicsx-env/bin/python scripts/import_mesh.py mesh.msh --orient --output mesh.json
```

`datasets/pignn.py` constructs the existing square/nonuniform, annulus, cylinder
and airfoil scalar manufactured families. Defaults are resolved before hashing
physical identity. Resolution, grading and angular sampling bias do not change
that identity. Geometry shape and physical coefficients do. Annulus physics and
mesh radii/centers must agree. These are scalar manufactured problems, not
learned flow datasets. The initial multigeometry experiment is a development
smoke run; it does not establish geometry-held-out generalization.
