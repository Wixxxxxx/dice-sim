# Dice Sim

A die with drilled pips, thrown on a felt casino table, and an answer to the question it raises: does the drilling favour some faces, and does the simulation agree with the theory?

**[Try it in your browser](https://wixxxxxx.github.io/dice-sim/)** (needs WebGPU: current Chrome or Edge, or Safari 26 and later)

![The window: a red acrylic die on green felt beside the basin maps and bias chart](docs/window.png)

```sh
cargo run --release                               # the window
cargo run --release -- analyze --load 10 --rolls 100000
cargo run --release -- snapshot out.png           # a picture, no window
```

In the window, drag to orbit, scroll to zoom and press Space to throw. On a phone, pinch to zoom; the panel sits under the table and shows one section at a time.

### In a browser

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130   # must match Cargo.lock
web/build.sh serve                                 # http://localhost:8080
```

It needs WebGPU. The bulk rolls run in web workers without shared memory, so `web/dist` can go on any static host with no special headers.

## What it finds

Drilling six pips removes more material than drilling one, so the centre of mass moves towards the low faces and the high faces come up more often. In a 16 mm die with 1 mm deep unfilled pips the shift is 45, 27 and 9 µm along the 1–6, 2–5 and 3–4 axes.

The table below exaggerates that shift ten times, with 100,000 rolls per column.

| Face | Undrilled, thrown | Drilled, gentle release | Exact theory, gentle | Drilled, thrown |
|---|---|---|---|---|
| 1 | 0.1655 | 0.1509 | 0.1539 | 0.1415 |
| 2 | 0.1678 | 0.1592 | 0.1586 | 0.1512 |
| 3 | 0.1682 | 0.1658 | 0.1636 | 0.1626 |
| 4 | 0.1667 | 0.1668 | 0.1689 | 0.1699 |
| 5 | 0.1665 | 0.1766 | 0.1745 | 0.1802 |
| 6 | 0.1654 | 0.1807 | 0.1805 | 0.1946 |
| Slope κ (± 0.011) | – | 0.200 | 0.184 | 0.356 |

- **Undrilled:** indistinguishable from fair (p = 0.54).
- **Released gently:** matches the exact theory. Compared one release at a time, simulation and theory name the same face for all 20,000 random orientations tested, so the differences in the table are sampling noise (standard error 0.0012 per face).
- **Thrown:** the bias points the same way but is about twice as strong as the gentle theory says. There is no exact theory for this case; bouncing changes the strength, and the simulation measures it.

At the real size of the shift, a million throws give 0.1642 for the 1 and 0.1697 for the 6 (± 0.0004), with κ = 0.37 ± 0.03. A fair die is ruled out (p ≈ 10⁻²⁵), and the undrilled control still looks fair (p = 0.50).

## Theory

Let `c` be the centre of mass relative to the die's centre, `r` the fillet radius and `b` the half-width of the cube inside the fillets. With `n` the direction of down as seen from the die, the centre of mass is at height

    h(n) = b (|n_x| + |n_y| + |n_z|) + r − c·n

A die released gently rolls downhill on this landscape. The basins of its six minima are the faces of the inner cube as seen from the centre of mass, so the probability of a face is the solid angle of the *opposite* face over 4π. To first order,

    P(face) = 1/6 + κ · (distance c leans away from the face) / b,   κ = 1/(π√3) ≈ 0.184

For any other way of throwing, the symmetry of the cube still forces this form as long as the offset is small. Only κ can change, so the faces keep the ratio 5 : 3 : 1 set by the pip differences.

## Simulation

- **Mass properties** are closed-form integrals over the rounded cube less 21 spherical caps.
- **Motion** conserves angular momentum exactly in flight and is second order in rotation. Step: 1/4000 s; a step four times finer gives the same κ within error.
- **Collision** is GJK on the sharp inner cube plus the fillet radius, so corners are true spheres. Impacts are located within the step by bisection.
- **Contact** solves for non-penetration, Coulomb friction and pivoting friction together, then applies restitution, limited so that an impact never adds energy.
- **Early stop:** a bulk roll ends once its energy is too low to tip over any edge, because its result can no longer change.

Restitution (0.45), friction (0.35) and the contact patch are plausible values for acrylic on felt, not measurements, and κ for thrown dice depends on them. The table is rigid: the cloth's give is represented only through those numbers.

## Layout

`src/` is a graphics-free library (`world.rs` is the physics, `theory.rs` the analysis, `lab.rs` the background experiments). `src/app/` is the window (`web.rs` is the browser's side of it), and `src/scene.wgsl` ray traces the same die geometry the physics rolls.
