//! Loop closure on walks around a circle, looking out at a wall, that end where they began.

use super::*;
use crate::sfm::loop_closure::{
    close_loops, solve_pose_graph, KeepMap, LocalRuns, LoopContext, LoopMap,
};
use kornia_algebra::linalg::rigid::umeyama_f64;
use std::collections::hash_map::Entry;
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
struct Walk {
    views: usize,
    points: usize,
    radius: f64,
    noise_px: f64,
    /// Share of the points seen on both passes that the matcher links into one track.
    linked: f64,
    /// Climb per turn. The wall repeats on every floor, so a link then joins two different
    /// places through a perfect two-view geometry: a false loop that is off by `climb`.
    climb: f64,
    /// Assumed focal length over the true one.
    focal: f64,
    seed: u64,
}

const WALK: Walk = Walk {
    views: 100,
    points: 2400,
    radius: 8.0,
    noise_px: 0.5,
    linked: 0.6,
    climb: 0.0,
    focal: 1.0,
    seed: 7,
};

struct Scene {
    cams: Vec<PinholeCamera>,
    gt: Vec<Pose3d>,
    tracks: Vec<FeatureTrack>,
}

impl Walk {
    /// 1.1 turns. A track follows a point for up to six views in a row.
    fn scene(&self) -> Scene {
        const DEPTH: f64 = 3.0;
        const FOLLOWED: usize = 6;
        let phi = |view: usize| 1.1 * TAU * view as f64 / self.views as f64;
        let gt: Vec<Pose3d> = (0..self.views)
            .map(|view| {
                let (s, c) = phi(view).sin_cos();
                let centre = Vec3F64::new(
                    self.radius * c,
                    self.radius * s,
                    self.climb * phi(view) / TAU,
                );
                let z = Vec3F64::new(c, s, 0.0);
                let x = z.cross(Vec3F64::new(0.0, 0.0, 1.0));
                let rotation = Mat3F64::from_cols(x, z.cross(x), z).transpose();
                Pose3d::new(rotation, -(rotation * centre))
            })
            .collect();
        let k = pinhole(500.0);
        let (mut rng, mut noise) = (Lcg(self.seed), Lcg(self.seed ^ 0xABCDEF));
        let mut tracks = Vec::new();
        for i in 0..self.points {
            // Extra points half way around put the seed pair there, so that both ends drift.
            let theta = match i % 20 {
                0 => TAU * (0.55 + 0.05 * rng.signed()),
                _ => TAU * rng.unit(),
            };
            let r = self.radius + DEPTH * (1.0 + 0.25 * rng.signed());
            let height = 0.45 * DEPTH * rng.signed();
            let seen: Vec<(usize, Vec2F64)> = (0..self.views)
                .filter_map(|view| {
                    let turn = ((phi(view) - theta) / TAU).round();
                    let floor = self.climb * (theta / TAU + turn);
                    let p = Vec3F64::new(r * theta.cos(), r * theta.sin(), height + floor);
                    let depth = gt[view].transform_point(&p).z;
                    let uv = project(p, &gt[view], &k);
                    let visible = (0.1..2.0 * DEPTH).contains(&depth)
                        && (0.0..640.0).contains(&uv.x)
                        && (0.0..480.0).contains(&uv.y);
                    let blur = Vec2F64::new(noise.signed(), noise.signed()) * self.noise_px;
                    visible.then_some((view, uv + blur))
                })
                .collect();
            let mut passes: Vec<Vec<(usize, Vec2F64)>> = cut(&seen)
                .map(|pass| {
                    let spare = pass.len().saturating_sub(FOLLOWED);
                    let from = (rng.unit() * (spare + 1) as f64) as usize;
                    pass[from..(from + FOLLOWED).min(pass.len())].to_vec()
                })
                .collect();
            if passes.len() > 1 && rng.unit() < self.linked {
                passes = vec![passes.concat()];
            }
            passes.retain(|obs| obs.len() >= 3);
            tracks.extend(passes.into_iter().map(|obs| FeatureTrack { obs }));
        }
        let assumed = pinhole(500.0 * self.focal);
        Scene {
            cams: vec![assumed; self.views],
            gt,
            tracks,
        }
    }
}

fn cut(obs: &[(usize, Vec2F64)]) -> impl Iterator<Item = &[(usize, Vec2F64)]> {
    obs.chunk_by(|x, y| y.0 - x.0 <= LOCAL_BA_NEIGHBOURS)
}

/// The scene with a map grown without its loops: each end carries the drift of a refined and
/// filtered reconstruction, and the tracks still link the two.
struct Torn {
    scene: Scene,
    map: LoopMap,
    a0: usize,
    norm0: Vec<Vec<(usize, Vec2F64)>>,
    config: ReconstructionConfig,
}

impl Torn {
    fn new(scene: Scene, config: ReconstructionConfig) -> Self {
        let (mut pieces, mut owner) = (Vec::new(), Vec::new());
        for (ti, track) in scene.tracks.iter().enumerate() {
            for piece in cut(&track.obs) {
                pieces.push(FeatureTrack {
                    obs: piece.to_vec(),
                });
                owner.push(ti);
            }
        }
        let grown = reconstruct_inner(&scene.cams, &[], &pieces, &config, None, true, true, false)
            .expect("the walk must reconstruct");
        let poses: Vec<Option<Pose3d>> = (grown.views.iter())
            .map(|v| v.map(|v| v.inverse()))
            .collect();
        let a0 = (poses.iter())
            .position(|p| *p == Some(Pose3d::IDENTITY.inverse()))
            .expect("the anchor holds the identity");
        let (norm0, _) = normalize_tracks(&scene.cams, &scene.tracks, None);
        let (of_piece, _) = normalize_tracks(&scene.cams, &pieces, None);
        let mut norm = norm0.clone();
        let mut point3d = HashMap::new();
        for p in &grown.points {
            let ti = owner[p.track_id];
            // Both ends may hold the point. The map of a torn track keeps one of them.
            if let Entry::Vacant(slot) = point3d.entry(ti) {
                slot.insert(p.position);
                norm[ti] = of_piece[p.track_id].clone();
            }
        }
        let norm_depth = norm.iter().map(|row| vec![None; row.len()]).collect();
        Self {
            map: LoopMap {
                poses,
                point3d,
                norm,
                norm_depth,
            },
            scene,
            a0,
            norm0,
            config,
        }
    }

    fn close(&self) -> Result<LoopMap, KeepMap> {
        self.with_context(|ctx| close_loops(&self.map, ctx, &mut SfmStats::default()))
    }

    /// `map` after the pose graph alone, before any bundle adjustment.
    fn pose_graph(&self, map: &LoopMap) -> LoopMap {
        self.with_context(|ctx| {
            let loops: Vec<VerifiedLoop> =
                loop_candidates(ctx.norm0, ctx.tracks, &map.poses, LOCAL_BA_NEIGHBOURS)
                    .iter()
                    .filter_map(|c| {
                        verify_loop_pair(c, ctx.tracks, ctx.cameras, &PinholeCamera::IDENTITY)
                    })
                    .collect();
            assert!(!loops.is_empty(), "the walk must revisit its start");
            let runs = LocalRuns::new(ctx.norm0, &map.poses);
            solve_pose_graph(map, &loops, &runs, ctx).expect("the pose graph must solve")
        })
    }

    fn with_context<T>(&self, run: impl FnOnce(&LoopContext) -> T) -> T {
        let norm_depth0: Vec<Vec<Option<f32>>> =
            self.norm0.iter().map(|r| vec![None; r.len()]).collect();
        run(&LoopContext {
            norm0: &self.norm0,
            norm_depth0: &norm_depth0,
            tracks: &self.scene.tracks,
            cameras: &self.scene.cams,
            tcfg: &TriangulationConfig {
                min_parallax_deg: self.config.min_parallax_deg,
                max_reprojection_error: self.config.max_reprojection_error,
                ..Default::default()
            },
            a0: self.a0,
            config: &self.config,
        })
    }
}

/// RMS distance of the camera centres to ground truth, after a similarity alignment.
fn ate(poses: &[Option<Pose3d>], gt: &[Pose3d]) -> f64 {
    let (est, want): (Vec<Vec3F64>, Vec<Vec3F64>) = (poses.iter().zip(gt))
        .filter_map(|(p, g)| Some((p.as_ref()?.inverse().translation, g.inverse().translation)))
        .unzip();
    let fit = umeyama_f64(&est, &want, None, true).expect("the walk must align");
    let squared: f64 = (est.iter().zip(&want))
        .map(|(e, w)| ((fit.r * *e) * fit.s + fit.t - *w).length().powi(2))
        .sum();
    (squared / est.len() as f64).sqrt()
}

/// Bits of everything a map publishes.
fn bits(poses: &[Option<Pose3d>], points: impl Iterator<Item = (usize, Vec3F64)>) -> Vec<u64> {
    let mut points: Vec<(usize, Vec3F64)> = points.collect();
    points.sort_unstable_by_key(|(id, _)| *id);
    let poses = poses.iter().flatten().flat_map(|p| {
        let rotation = p.rotation.to_cols_array();
        rotation.into_iter().chain(p.translation.to_array())
    });
    let points = points.iter().flat_map(|(_, p)| p.to_array());
    poses.chain(points).map(f64::to_bits).collect()
}

fn reconstruct_walk(scene: &Scene, config: &ReconstructionConfig, close: bool) -> Reconstruction {
    let (cams, tracks) = (&scene.cams, &scene.tracks);
    reconstruct_inner(cams, &[], tracks, config, None, true, true, close).expect("reconstruct")
}

fn assert_same_map(a: &Reconstruction, b: &Reconstruction) {
    let of = |r: &Reconstruction| {
        let points = r.points.iter().map(|p| (p.track_id, p.position));
        let seen: Vec<(usize, usize)> = r.observations.iter().map(|o| (o.view, o.point)).collect();
        (bits(&r.views, points), seen)
    };
    assert!(of(a) == of(b), "the maps must agree bit for bit");
}

#[test]
fn closes_a_loop_that_drift_tore_open() {
    // The drift comes from pixel noise alone, then also from a focal length 3% off.
    for focal in [1.0, 0.97] {
        let torn = Torn::new(
            Walk { focal, ..WALK }.scene(),
            ReconstructionConfig::new(0.0),
        );
        let closed = torn.close().expect("a true loop must close");
        let before = ate(&torn.map.poses, &torn.scene.gt);
        let after = ate(&closed.poses, &torn.scene.gt);
        println!("focal {focal}: ATE {before:.4} -> {after:.4}");
        assert!(after < 0.5 * before, "ATE {before} -> {after}");

        let again = torn.close().expect("a true loop must close");
        let of = |m: &LoopMap| bits(&m.poses, m.point3d.iter().map(|(k, p)| (*k, *p)));
        assert!(of(&closed) == of(&again), "the stage must be deterministic");
        assert_eq!(closed.norm, again.norm);
    }
}

#[test]
fn pose_graph_brings_the_ends_together_at_any_map_scale() {
    let walk = Walk {
        focal: 0.97,
        ..WALK
    };
    let torn = Torn::new(walk.scene(), ReconstructionConfig::new(0.0));
    let solved = torn.pose_graph(&torn.map);
    let before = ate(&torn.map.poses, &torn.scene.gt);
    let after = ate(&solved.poses, &torn.scene.gt);
    println!("pose graph alone: ATE {before:.4} -> {after:.4}");
    assert!(after < 0.2 * before, "ATE {before} -> {after}");

    const SCALE: f64 = 0.1;
    let mut small = torn.map.clone();
    for pose in small.poses.iter_mut().flatten() {
        *pose = Pose3d::new(pose.rotation, pose.translation * SCALE);
    }
    for p in small.point3d.values_mut() {
        *p *= SCALE;
    }
    let small = torn.pose_graph(&small);
    for (a, b) in solved.poses.iter().zip(&small.poses) {
        let (a, b) = (a.unwrap(), b.unwrap());
        let gap = (a.translation * SCALE - b.translation).length();
        assert!(gap < 1e-3 * SCALE, "the map scale moved a pose by {gap}");
    }
}

/// The last views look at an exact copy, one floor up, of what the first ones saw. Two-view
/// geometry cannot object, and neither can other pairs: all of them agree on the same shift.
#[test]
fn rejects_a_loop_to_a_copy_of_the_place() {
    // The last shift is 3% of the walk, with pixels noisy enough to hide it from an error ratio.
    for (climb, noise_px, seed) in [(3.0, 0.5, 7), (3.0, 0.5, 8), (1.5, 1.0, 7)] {
        let walk = Walk {
            climb,
            noise_px,
            seed,
            ..WALK
        };
        let torn = Torn::new(walk.scene(), ReconstructionConfig::new(0.0));
        // This verdict comes last: the pairs verified, the graph solved, and the loop held.
        assert_eq!(torn.close().err(), Some(KeepMap::LocalErrorGrew));
    }
}

#[test]
fn keeps_the_map_when_no_loop_edge_can_be_measured() {
    let mut torn = Torn::new(WALK.scene(), ReconstructionConfig::new(0.0));
    torn.config.min_parallax_deg = 180.0;
    assert_eq!(torn.close().err(), Some(KeepMap::NoSolve));
}

#[test]
fn leaves_a_map_that_holds_its_loop_unchanged() {
    // Noisy pixels: the two-view measurement and the map disagree, and the map must win.
    let scene = WALK.scene();
    let config = ReconstructionConfig::new(0.0);
    let without = reconstruct_walk(&scene, &config, false);
    let (norm0, _) = normalize_tracks(&scene.cams, &scene.tracks, None);
    let verified = loop_candidates(&norm0, &scene.tracks, &without.views, LOCAL_BA_NEIGHBOURS)
        .iter()
        .filter_map(|c| verify_loop_pair(c, &scene.tracks, &scene.cams, &PinholeCamera::IDENTITY))
        .count();
    assert!(verified > 0, "the walk must have a loop to leave alone");
    assert_same_map(&without, &reconstruct_walk(&scene, &config, true));
}

#[test]
fn leaves_a_walk_without_a_loop_unchanged() {
    let (cams, gt, tracks) = walkthrough(24, 120, 0.4);
    let scene = Scene { cams, gt, tracks };
    let config = ReconstructionConfig::new(0.0);
    let without = reconstruct_walk(&scene, &config, false);
    assert_same_map(&without, &reconstruct_walk(&scene, &config, true));
}

/// Growth closes most loops itself. With a strict filter and a focal length 5% off, these walks
/// reach the stage with an open one. On the last, bundle adjustment tears it open again, and
/// keeping that result would triple the error.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "six reconstructions of 100 views; runs in the release test job"
)]
fn reconstruct_is_more_accurate_with_the_stage() {
    let config = ReconstructionConfig {
        max_reprojection_error: 0.004,
        robust_scale_sq: 0.004f32.powi(2),
        ..ReconstructionConfig::new(0.0)
    };
    let gains = [8, 18, 19].map(|seed| {
        let walk = Walk {
            focal: 1.05,
            linked: 0.3,
            seed,
            ..WALK
        };
        let scene = walk.scene();
        let [without, with] = [false, true].map(|close| {
            let map = reconstruct_walk(&scene, &config, close);
            let poses: Vec<_> = map.views.iter().map(|v| v.map(|v| v.inverse())).collect();
            ate(&poses, &scene.gt)
        });
        println!("seed {seed}: ATE {without:.4} -> {with:.4}");
        assert!(with <= without, "seed {seed}: ATE {without} -> {with}");
        without / with
    });
    // One is enough: which of the maps tears depends on the rounding of the platform.
    assert!(gains.iter().any(|g| *g > 1.5), "gains {gains:?}");
}
