//! Loop closure for [`super::reconstruct`], between the grow loop and the terminal solve.
//!
//! The grow loop closes most loops on its own, because the tracks that bridge a revisit take part
//! in PnP and bundle adjustment. When drift pushes the two ends further apart than the
//! reprojection filter tolerates, it drops those sightings and the map stays torn. [`close_loops`]
//! repairs that case: a pose graph brings the ends together, and bundle adjustment settles the map.

use std::collections::HashMap;

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
use kornia_3d::pose::{Pose3d, TriangulationConfig};
use kornia_algebra::{Vec2F64, Vec3F64};

use super::{
    complete_tracks, filter_points, loop_candidates, norm_residual, refine_in_place,
    triangulate_new, verify_loop_pair, VerifiedLoop, FILTER_REPROJ_SLACK, LOCAL_BA_NEIGHBOURS,
};
use crate::types::{FeatureTrack, ReconstructionConfig, SfmStats};

/// Error that closing a loop may add, in quadrature, to the median error of the loop-free evidence:
/// 0.1 px at a focal length of 500 px. Unlike in a ratio, pixel noise cancels out.
///
/// On synthetic walks, true loops added up to 1.8e-4 with a focal length up to 3% off, and false
/// loops that shift the end by 3% of the walk added 2.2e-4 or more.
const MAX_LOCAL_STRAIN: f64 = 2e-4;

/// Normalized observations of one track, as `(view, point)`.
type Row = Vec<(usize, Vec2F64)>;

/// The state the grow loop hands over: world→camera poses, points by track, and the observations
/// that are in the map.
#[derive(Clone)]
pub(super) struct LoopMap {
    pub poses: Vec<Option<Pose3d>>,
    pub point3d: HashMap<usize, Vec3F64>,
    pub norm: Vec<Row>,
    pub norm_depth: Vec<Vec<Option<f32>>>,
}

/// The inputs of [`close_loops`] that the reconstruction never changes.
pub(super) struct LoopContext<'a> {
    pub norm0: &'a [Row],
    pub norm_depth0: &'a [Vec<Option<f32>>],
    pub tracks: &'a [FeatureTrack],
    pub cameras: &'a [PinholeCamera],
    pub tcfg: &'a TriangulationConfig,
    pub a0: usize,
    pub config: &'a ReconstructionConfig,
}

/// Why [`close_loops`] kept the map it was given.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum KeepMap {
    /// No verified revisit that the map does not hold already.
    NoOpenLoop,
    /// The pose graph or a bundle adjustment failed.
    NoSolve,
    /// Bundle adjustment pulled a loop apart again.
    LoopStillOpen,
    /// The evidence that does not depend on the loop fits worse.
    LocalErrorGrew,
}

/// Re-solves the map against the verified revisits that it does not hold yet. `stats` counts the
/// work of a result that is kept, but not its time.
///
/// The pose graph lowers the error of a false loop as well as that of a true one, so its cost
/// proves nothing. The result is kept only if, after bundle adjustment, the loops hold and the
/// observations fit as well as before once every track is cut at its loop gap, which takes the
/// loop itself out of the comparison.
///
/// A false loop that bends the walk less than [`MAX_LOCAL_STRAIN`] shows still passes, even if it
/// shifts the end further than drift would. Scale drift is not modelled by the pose graph.
///
/// # Errors
///
/// [`KeepMap`] tells why `map` must stay as it is.
pub(super) fn close_loops(
    map: &LoopMap,
    ctx: &LoopContext,
    stats: &mut SfmStats,
) -> Result<LoopMap, KeepMap> {
    let loops: Vec<VerifiedLoop> =
        loop_candidates(ctx.norm0, ctx.tracks, &map.poses, LOCAL_BA_NEIGHBOURS)
            .iter()
            .filter(|c| !ctx.holds_pair(map, c.a, c.b))
            .filter_map(|c| verify_loop_pair(c, ctx.tracks, ctx.cameras, &PinholeCamera::IDENTITY))
            .collect();
    let first = (loops.iter().map(|v| v.a).min()).ok_or(KeepMap::NoOpenLoop)?;
    let last = (loops.iter().map(|v| v.b).max()).ok_or(KeepMap::NoOpenLoop)?;

    let runs = LocalRuns::new(ctx.norm0, &map.poses);
    let mut closed = solve_pose_graph(map, &loops, &runs, ctx).ok_or(KeepMap::NoSolve)?;
    let mut work = SfmStats::default();
    ctx.maintain(&mut closed, &mut work);
    ctx.refine(&mut closed)?;
    ctx.maintain(&mut closed, &mut work);

    // The grow loop may hand over a map it has not fully refined. Without the same solve, that
    // alone could make the closed map look better.
    let mut open = map.clone();
    ctx.refine(&mut open)?;

    let error = |m: &LoopMap| runs.median_error(&m.poses, first, last, ctx);
    let (before, after) = (error(&open), error(&closed));
    let held = (loops.iter()).filter(|v| ctx.holds_pair(&closed, v.a, v.b));
    let (held, n) = (held.count(), loops.len());
    if std::env::var_os("KORNIA_CALIB_DEBUG").is_some() {
        eprintln!("[calib] loop: closed {held} of {n}, local error {before:.2e} -> {after:.2e}");
    }
    if held < n {
        return Err(KeepMap::LoopStillOpen);
    }
    if !after.is_finite() || after > before.hypot(MAX_LOCAL_STRAIN) {
        return Err(KeepMap::LocalErrorGrew);
    }
    stats.completed_obs += work.completed_obs;
    stats.filtered_points += work.filtered_points;
    Ok(closed)
}

/// `map` with its poses corrected by a pose graph, and each point moved with a view that sees it.
///
/// The graph chains consecutive registered views with the relative poses of the map and adds one
/// edge per loop. An edge weighs radians and lengths alike, so lengths are divided by the median
/// scene depth: a rotation of 0.01 and a shift of 0.01 depths then move the image about as much,
/// and the result does not depend on the arbitrary scale of the map.
pub(super) fn solve_pose_graph(
    map: &LoopMap,
    loops: &[VerifiedLoop],
    runs: &LocalRuns,
    ctx: &LoopContext,
) -> Option<LoopMap> {
    let points = runs.triangulate(&map.poses, ctx);
    let depth = |view: usize, p: &Vec3F64| map.poses[view].map(|t| t.transform_point(p).z);
    let depths = (points.iter()).filter_map(|(run, p)| depth(runs.rows[*run][0].0, p));
    let unit = median(depths.collect())?;
    let edge = |a: usize, b: usize, t_a_to_b: Pose3d, length: f64| {
        Some(PgoEdge {
            pose_a: a,
            pose_b: b,
            t_ab_meas: scaled(&t_a_to_b, length / unit).to_se3()?,
            weight: 1.0,
        })
    };

    let all = 0..map.poses.len();
    let views: Vec<usize> = all.filter(|c| map.poses[*c].is_some()).collect();
    let mut edges = Vec::with_capacity(views.len() + loops.len());
    for w in views.windows(2) {
        let t_a_to_b = Pose3d::between(&map.poses[w[0]]?, &map.poses[w[1]]?);
        edges.push(edge(w[0], w[1], t_a_to_b, 1.0)?);
    }
    let chain = edges.len();
    for v in loops {
        // The pair measures its translation only up to length. The drifted poses have the wrong
        // one, but the points seen from around either end have the scale of the map.
        let mut scales = Vec::new();
        for (near, far, t) in [(v.a, v.b, v.t_a_to_b), (v.b, v.a, v.t_a_to_b.inverse())] {
            let pair = [Some(Pose3d::IDENTITY), Some(t)];
            for (run, row) in runs.rows.iter().enumerate() {
                let (Some(p), Some(uv_near), Some(uv_far)) = (
                    points.get(&run),
                    sighting(row, near),
                    sighting(&ctx.norm0[runs.track[run]], far),
                ) else {
                    continue;
                };
                let mut q = HashMap::new();
                let sightings = [vec![(0, uv_near), (1, uv_far)]];
                triangulate_new(
                    &mut q,
                    &sightings,
                    &pair,
                    &PinholeCamera::IDENTITY,
                    ctx.tcfg,
                );
                scales.extend(q.get(&0).and_then(|q| Some(depth(near, p)? / q.z)));
            }
        }
        if let Some(length) = median(scales) {
            edges.push(edge(v.a, v.b, v.t_a_to_b, length)?);
        }
    }
    if edges.len() == chain {
        return None;
    }

    let start: Vec<Pose3d> = (map.poses.iter())
        .map(|p| scaled(&p.unwrap_or(Pose3d::IDENTITY), 1.0 / unit))
        .collect();
    let solved = pose_graph_optimize(&start, &edges, &[ctx.a0], &PgoParams::default());
    let solved = solved.ok().filter(|s| s.converged)?;

    let mut out = map.clone();
    for &c in &views {
        out.poses[c] = Some(scaled(&solved.poses[c], unit));
    }
    for (ti, p) in out.point3d.iter_mut() {
        let mut seen_by = map.norm[*ti].iter().map(|(c, _)| *c);
        if let Some(c) = seen_by.find(|c| map.poses[*c].is_some()) {
            let in_camera = map.poses[c]?.transform_point(p);
            *p = out.poses[c]?.inverse().transform_point(&in_camera);
        }
    }
    Some(out)
}

impl LoopContext<'_> {
    fn threshold(&self) -> f64 {
        FILTER_REPROJ_SLACK * self.config.max_reprojection_error
    }

    /// Whether at least half of the tracks that views `a` and `b` share have a point in `map` that
    /// reprojects into both of them.
    fn holds_pair(&self, map: &LoopMap, a: usize, b: usize) -> bool {
        let (mut shared, mut held) = (0, 0);
        for (ti, row) in self.norm0.iter().enumerate() {
            let (Some(uv_a), Some(uv_b)) = (sighting(row, a), sighting(row, b)) else {
                continue;
            };
            let fits = |view: usize, uv: Vec2F64| {
                let seen = map.poses[view].zip(map.point3d.get(&ti));
                seen.and_then(|(pose, p)| norm_residual(&pose, *p, uv))
                    .is_some_and(|e| e <= self.threshold())
            };
            shared += 1;
            held += usize::from(fits(a, uv_a) && fits(b, uv_b));
        }
        2 * held >= shared
    }

    fn refine(&self, map: &mut LoopMap) -> Result<(), KeepMap> {
        refine_in_place(
            &mut map.poses,
            &mut map.point3d,
            &map.norm,
            &map.norm_depth,
            &PinholeCamera::IDENTITY,
            self.a0,
            self.config,
            None,
            self.config.max_iterations,
        )
        .map_err(|_| KeepMap::NoSolve)
    }

    /// The grow loop's filter, track completion and triangulation.
    ///
    /// Completes tracks whatever [`ReconstructionConfig::complete_tracks`] says: without the
    /// sightings across the seam, bundle adjustment has nothing that keeps the loop closed.
    fn maintain(&self, map: &mut LoopMap, stats: &mut SfmStats) {
        let (cloud, norm, depth) = (&mut map.point3d, &mut map.norm, &mut map.norm_depth);
        let (poses, threshold) = (&map.poses, self.threshold());
        let (norm0, depth0) = (self.norm0, self.norm_depth0);
        stats.filtered_points += filter_points(cloud, norm, depth, poses, threshold);
        stats.completed_obs += complete_tracks(cloud, norm, depth, norm0, depth0, poses, threshold);
        triangulate_new(cloud, norm, poses, &PinholeCamera::IDENTITY, self.tcfg);
    }
}

/// The tracks cut wherever consecutive sightings are more than [`LOCAL_BA_NEIGHBOURS`] views
/// apart, the gap that makes a pair a loop candidate. No run relies on a loop being true.
pub(super) struct LocalRuns {
    /// At least two registered sightings each, in view order.
    rows: Vec<Row>,
    /// The track each run was cut from.
    track: Vec<usize>,
}

impl LocalRuns {
    pub(super) fn new(norm0: &[Row], poses: &[Option<Pose3d>]) -> Self {
        let (mut rows, mut track) = (Vec::new(), Vec::new());
        for (ti, row) in norm0.iter().enumerate() {
            let registered = row.iter().filter(|(c, _)| poses[*c].is_some());
            let mut row: Row = registered.copied().collect();
            row.sort_unstable_by_key(|(c, _)| *c);
            for run in row.chunk_by(|x, y| y.0 - x.0 <= LOCAL_BA_NEIGHBOURS) {
                if run.len() >= 2 {
                    rows.push(run.to_vec());
                    track.push(ti);
                }
            }
        }
        Self { rows, track }
    }

    /// One point per run, from that run alone.
    fn triangulate(&self, poses: &[Option<Pose3d>], ctx: &LoopContext) -> HashMap<usize, Vec3F64> {
        let mut points = HashMap::new();
        triangulate_new(
            &mut points,
            &self.rows,
            poses,
            &PinholeCamera::IDENTITY,
            ctx.tcfg,
        );
        points
    }

    /// Median reprojection error of the runs between views `first` and `last`. A sighting without
    /// a point counts as infinitely wrong.
    fn median_error(
        &self,
        poses: &[Option<Pose3d>],
        first: usize,
        last: usize,
        ctx: &LoopContext,
    ) -> f64 {
        let points = self.triangulate(poses, ctx);
        let mut errors = Vec::new();
        let inside = |row: &Row| row.iter().all(|(c, _)| (first..=last).contains(c));
        for (run, row) in (self.rows.iter().enumerate()).filter(|(_, row)| inside(row)) {
            errors.extend(row.iter().map(|(c, uv)| {
                let seen = poses[*c].zip(points.get(&run));
                seen.and_then(|(pose, p)| norm_residual(&pose, *p, *uv))
                    .unwrap_or(f64::INFINITY)
            }));
        }
        median(errors).unwrap_or(f64::INFINITY)
    }
}

fn sighting(row: &Row, view: usize) -> Option<Vec2F64> {
    row.iter().find(|(c, _)| *c == view).map(|(_, uv)| *uv)
}

fn scaled(pose: &Pose3d, factor: f64) -> Pose3d {
    Pose3d::new(pose.rotation, pose.translation * factor)
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    values.sort_unstable_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}
