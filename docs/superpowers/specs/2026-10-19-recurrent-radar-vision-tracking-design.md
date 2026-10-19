# Recurrent Radar–Vision Tracking Design

## Intent and scope

Build a research-grade, end-to-end PyTorch baseline for fixed roadside cameras and vendor radar target lists. The system must preserve compact per-vehicle state through long radar loss and severe visual occlusion, then update the original lifecycle identity when observations return. It only promises continuity for vehicles observed previously; it does not hallucinate never-observed vehicles.

The implementation is deliberately compact: a convolutional image encoder, target-list MLP, persistent and birth queries, geometry-biased modality reads, target-level fusion, relation attention, an exact gated memory bypass, explicit dynamics heads, and a conservative streaming lifecycle manager. It does not add BEV feature maps, raw-point processing, Mamba, graph networks, or hard queue rules.

## Verified repository and data facts

- The Git root is `/data/projects/TrafficFuse/trafficfuse`, on `main`, with pre-existing user changes to `.gitignore` and two Depth Anything planning documents. They are outside this task and must not be staged.
- No project `AGENTS.md` and no symlinks exist under the target directory.
- The system Python is 3.10.12 but initially has no project dependencies or PyTorch. GPU access is not visible from the current sandbox; an earlier output artifact reports an RTX 5090 but that is historical evidence, not the current runtime state.
- `/data/datasets/V2X-Radar-I` exists and provides images, per-frame calibration, point radar and KITTI-like labels. It has no timestamps and its target IDs are frame-local, so it cannot validate stopped-vehicle identity continuity. Its calibration can still exercise projection code against a real file.
- `/data/datasets/v2xscenes` contains short timestamped camera/LiDAR cooperative scenes, but no confirmed vendor radar target-list schema. It is not treated as the requested real training source.

## Public data contract

Each frame contains `images [B,3,H,W]`, `radar_attrs [B,M,d_r]`, `radar_attr_present [B,M,d_r]`, `radar_valid_mask [B,M]`, explicit radar road positions and optional velocities, `delta_t [B]`, and optional `road_to_image [B,3,3]` homographies plus validity flags. Missing numeric attributes are paired with presence bits before normalization; a missing value is never silently treated as a measured zero.

Ground truth is a separate training-only structure with stable string/integer IDs, position, optional velocity and box targets, existence labels, and per-field validity. Model and streaming tracker signatures do not accept ground truth.

The standard JSONL adapter consumes a manifest of ordered sequences and explicit field mappings. It validates sequence ordering, shape, timestamps, labels, calibration, and split membership. It never guesses vendor field meanings. Unknown real fields remain an integration error documented in `docs/context.md`.

## Model data flow

1. The CNN returns a spatial map, projects it to `D`, adds 2-D positional encoding, and flattens it to image tokens `[B,L,D]` without global pooling.
2. The radar encoder concatenates normalized values and presence bits, producing tokens `[B,M,D]`; position, velocity and age stay explicit for geometry biases.
3. A prior `p_prev + v_prev * delta_t` feeds the state encoder. Valid historical memory plus state embedding forms old queries. Fixed learned birth queries with learned reference positions form new queries.
4. Separate visual and radar cross-attention modules append a learned no-match token. Radar scores include relative position, relative velocity (when present), and time difference. Visual scores include the distance between projected road references and spatial token centers when calibration is valid; otherwise the branch uses global attention and records the degradation.
5. A fusion MLP combines query, both contexts and explicit modality-support features. Relation attention adds pairwise road-position/velocity bias and masks only padding/invalid candidates, not temporarily unobserved historical tracks.
6. Historical memory uses `next=(1-gate)*old+gate*candidate` with a per-channel gate and no transform after the blend. Birth memory uses an independent initializer.
7. Position is prior plus a residual; velocity and existence logits are separate heads. Output track IDs are lifecycle metadata and never model embeddings.

## Training and lifecycle

Training binds an established slot to a stable ground-truth ID for the rest of a sequence. Only unseen IDs are assigned one-to-one to birth queries. Unknown labels are masked rather than made negative. TBPTT carries state between chunks and detaches tensors at boundaries without clearing them. Checkpoints store model/optimizer/step and restart at a sequence boundary; they do not serialize an arbitrary live state into another sequence.

Streaming inference has no GT input. The lifecycle manager allocates monotonically increasing IDs, keeps low-score internal memory until an existence-based patience rule retires it, separates output threshold from retirement, and suppresses a birth near an accepted historical prediction as an explicitly documented conservative post-process. If accepted births exceed free capacity it raises a capacity error instead of silently discarding them. Sequence reset clears every batch member independently.

## Validation strategy

Unit tests cover empty and padded radar, permutation behavior, empty histories/ground truth, batch isolation/reset, gradient reachability, NaN safety, detach semantics, absence of GT in streaming APIs, old/birth memory indexing, exact closed-gate behavior, and projection boundaries. A deterministic synthetic sequence models entry, deceleration, stop, radar disappearance, visual occlusion, neighboring motion, reappearance under a changed vendor ID, and exit. A bounded CPU overfit run checks learning on this sequence; evaluation separately reports hold-last, persistent-no-relation and full-model results.

Passing code/tests or a synthetic overfit does not establish real-scene accuracy. A real two-minute parking sequence remains unverified until the company target-list schema, timestamps, stable labels and calibration are supplied.

