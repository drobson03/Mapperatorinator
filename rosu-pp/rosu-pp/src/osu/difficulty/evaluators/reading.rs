use std::f64::consts::PI;

use crate::{
    any::difficulty::object::IDifficultyObject,
    osu::difficulty::object::OsuDifficultyObject,
    util::{
        difficulty::{norm, reverse_lerp, smootherstep},
        float_ext::FloatExt,
    },
};

pub struct ReadingEvaluator;

impl ReadingEvaluator {
    const READING_WINDOW_SIZE: f64 = 3000.0;
    const DISTANCE_INFLUENCE_THRESHOLD: f64 = OsuDifficultyObject::NORMALIZED_DIAMETER as f64 * 1.5;

    pub fn evaluate_diff_of<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
        hidden: bool,
    ) -> f64 {
        if curr.base.is_spinner() || curr.idx == 0 {
            return 0.0;
        }

        let next_obj = curr.next(0, diff_objects);

        let velocity = (curr.lazy_jump_dist / curr.adjusted_delta_time).max(1.0);

        let current_visible_density = Self::retrieve_current_visible_object_density(curr, diff_objects);
        let past_obj_influence = Self::get_past_object_difficulty_influence(curr, diff_objects);
        let constant_angle_nerf = Self::get_constant_angle_nerf_factor(curr, diff_objects);

        let note_density_diff = Self::calculate_density_difficulty(
            next_obj,
            velocity,
            constant_angle_nerf,
            past_obj_influence,
            current_visible_density,
        );

        let hidden_diff = if hidden {
            Self::calculate_hidden_difficulty(
                curr,
                diff_objects,
                past_obj_influence,
                current_visible_density,
                velocity,
                constant_angle_nerf,
            )
        } else {
            0.0
        };

        let preempt_diff =
            Self::calculate_preempt_difficulty(velocity, constant_angle_nerf, curr.preempt);

        let mut reading_diff = norm(1.5, [preempt_diff, hidden_diff, note_density_diff]);
        reading_diff *= Self::high_bpm_bonus(curr.adjusted_delta_time);

        reading_diff
    }

    fn calculate_density_difficulty(
        next_obj: Option<&OsuDifficultyObject>,
        velocity: f64,
        constant_angle_nerf: f64,
        past_obj_influence: f64,
        current_visible_density: f64,
    ) -> f64 {
        const DENSITY_MULTIPLIER: f64 = 2.4;
        const DENSITY_DIFFICULTY_BASE: f64 = 2.5;

        let mut future_obj_influence = current_visible_density.sqrt();
        if let Some(next) = next_obj {
            future_obj_influence *=
                smootherstep(next.lazy_jump_dist, 15.0, Self::DISTANCE_INFLUENCE_THRESHOLD);
        }

        let mut note_density_diff =
            (past_obj_influence + future_obj_influence).powf(1.7) * 0.4 * constant_angle_nerf * velocity;

        note_density_diff = (note_density_diff - DENSITY_DIFFICULTY_BASE).max(0.0);
        note_density_diff = note_density_diff.powf(0.45) * DENSITY_MULTIPLIER;

        note_density_diff
    }

    fn calculate_preempt_difficulty(
        velocity: f64,
        constant_angle_nerf: f64,
        preempt: f64,
    ) -> f64 {
        const PREEMPT_BALANCING_FACTOR: f64 = 140_000.0;
        const PREEMPT_STARTING_POINT: f64 = 500.0;

        let preempt_diff = ((PREEMPT_STARTING_POINT - preempt + (preempt - PREEMPT_STARTING_POINT).abs())
            / 2.0)
            .powf(2.5)
            / PREEMPT_BALANCING_FACTOR;

        preempt_diff * constant_angle_nerf * velocity
    }

    fn calculate_hidden_difficulty<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
        past_obj_influence: f64,
        current_visible_density: f64,
        velocity: f64,
        constant_angle_nerf: f64,
    ) -> f64 {
        const HIDDEN_MULTIPLIER: f64 = 0.28;

        let preempt_factor = curr.preempt.powf(2.2) * 0.01;
        let density_factor = (current_visible_density + past_obj_influence).powf(3.3) * 3.0;

        let mut hidden_diff =
            (preempt_factor + density_factor) * constant_angle_nerf * velocity * 0.01;
        hidden_diff = hidden_diff.powf(0.4) * HIDDEN_MULTIPLIER;

        if let Some(prev) = curr.previous(0, diff_objects)
            && FloatExt::eq(curr.lazy_jump_dist, 0.0)
            && FloatExt::eq(curr.opacity_at(prev.base.start_time, true), 0.0)
            && prev.start_time > curr.start_time - curr.preempt
        {
            hidden_diff += HIDDEN_MULTIPLIER * 2500.0 / curr.adjusted_delta_time.powf(1.5);
        }

        hidden_diff
    }

    fn get_past_object_difficulty_influence<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let mut past_influence = 0.0;

        for i in 0..curr.idx {
            let Some(loop_obj) = curr.previous(i, diff_objects) else {
                break;
            };

            if curr.start_time - loop_obj.start_time > Self::READING_WINDOW_SIZE
                || loop_obj.start_time < curr.start_time - curr.preempt
            {
                break;
            }

            let mut loop_diff = curr.opacity_at(loop_obj.base.start_time, false);
            loop_diff *=
                smootherstep(loop_obj.lazy_jump_dist, 15.0, Self::DISTANCE_INFLUENCE_THRESHOLD);

            let time_between = curr.start_time - loop_obj.start_time;
            loop_diff *= Self::get_time_nerf_factor(time_between);

            past_influence += loop_diff;
        }

        past_influence
    }

    fn retrieve_current_visible_object_density<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let mut visible_count = 0.0;
        let mut next_idx = 0usize;

        while let Some(hit_obj) = curr.next(next_idx, diff_objects) {
            if hit_obj.start_time - curr.start_time > Self::READING_WINDOW_SIZE
                || curr.start_time < hit_obj.start_time - hit_obj.preempt
            {
                break;
            }

            let time_between = hit_obj.start_time - curr.start_time;
            visible_count +=
                hit_obj.opacity_at(curr.base.start_time, false) * Self::get_time_nerf_factor(time_between);

            next_idx += 1;
        }

        visible_count
    }

    fn get_constant_angle_nerf_factor<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        const MIN_ANGLE_RELEVANCY_TIME: f64 = 2000.0;
        const MAX_ANGLE_RELEVANCY_TIME: f64 = 200.0;

        let mut constant_angle_count = 0.0;
        let mut index = 0usize;
        let mut current_time_gap = 0.0;

        let mut loop_prev0 = curr;
        let mut loop_prev1: Option<&OsuDifficultyObject<'a>> = None;
        let mut loop_prev2: Option<&OsuDifficultyObject<'a>> = None;

        while current_time_gap < MIN_ANGLE_RELEVANCY_TIME {
            let Some(loop_obj) = curr.previous(index, diff_objects) else {
                break;
            };

            let long_interval_factor = 1.0
                - reverse_lerp(
                    loop_obj.adjusted_delta_time,
                    MAX_ANGLE_RELEVANCY_TIME,
                    MIN_ANGLE_RELEVANCY_TIME,
                );

            if let Some((loop_angle, curr_angle)) = loop_obj.angle.zip(curr.angle) {
                let angle_diff = (curr_angle - loop_angle).abs();
                let mut angle_diff_alt = PI;

                if let (Some(a0), Some(a1), Some(a2)) = (
                    loop_prev0.angle,
                    loop_prev1.and_then(|o| o.angle),
                    loop_prev2.and_then(|o| o.angle),
                ) {
                    angle_diff_alt = (a1 - loop_angle).abs() + (a2 - a0).abs();

                    let mut weight = 1.0;
                    weight *= reverse_lerp(loop_angle.min(a0) * 180.0 / PI, 20.0, 5.0);
                    weight *= reverse_lerp(loop_angle.max(a0) * 180.0 / PI, 60.0, 120.0);

                    angle_diff_alt = f64::lerp(PI, 0.1 * angle_diff_alt, weight);
                }

                let stack_factor = smootherstep(
                    loop_obj.lazy_jump_dist,
                    0.0,
                    f64::from(OsuDifficultyObject::NORMALIZED_RADIUS),
                );

                constant_angle_count +=
                    (3.0 * 30.0_f64.to_radians().min(angle_diff.min(angle_diff_alt) * stack_factor))
                        .cos()
                        * long_interval_factor;
            }

            current_time_gap = curr.start_time - loop_obj.start_time;
            index += 1;

            loop_prev2 = loop_prev1;
            loop_prev1 = Some(loop_prev0);
            loop_prev0 = loop_obj;
        }

        (2.0 / constant_angle_count).clamp(0.2, 1.0)
    }

    fn get_time_nerf_factor(delta_time: f64) -> f64 {
        (2.0 - delta_time / (Self::READING_WINDOW_SIZE / 2.0)).clamp(0.0, 1.0)
    }

    fn high_bpm_bonus(ms: f64) -> f64 {
        1.0 / (1.0 - 0.8_f64.powf(ms / 1000.0))
    }
}
