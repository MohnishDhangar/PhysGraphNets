# Flow PIGNN M1 architecture decision

Retain the repository's native Taylor–Hood ordering. Velocity lives at
vertices and edge midpoints and pressure lives at vertices. Message passing
uses the P2 points in a conforming triangle; the pressure head is decoded
only at vertices. Essential velocity is assigned in physical units at each
requested time. A raw traction pressure and zero Dirichlet outlet pressure
are separate discrete conventions. A constant shift leaves a pressure
difference intact, but cannot reproduce a different outlet boundary condition.

M1 reuses optional CPU Torch with float64 and sparse FE operators from the
numerical package. No dependency phase change is needed. The DeepMind and
PhysicsNeMo examples motivate encode–process–decode and residual messages.
PhyMPGN motivates time-aware updates. Use the native discrete divergence
for the physics term. Defer BSMS until depth or latency is measured as a
limitation, and defer Kim-style solver-in-loop closure until the direct
rollout and its wake errors are measured.

[MeshGraphNets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) · [PhysicsNeMo](https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/vortex_shedding_mgn) · [PhyMPGN](https://github.com/intell-sci-comput/PhyMPGN) · [BSMS-GNN](https://github.com/Eydcao/BSMS-GNN) · [Solver-in-loop closure](https://arxiv.org/abs/2307.13533)
