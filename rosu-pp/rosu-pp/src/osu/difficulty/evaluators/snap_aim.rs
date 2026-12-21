use crate::{
    any::difficulty::object::IDifficultyObject,
    osu::difficulty::object::OsuDifficultyObject,
    util::difficulty::{milliseconds_to_bpm, reverse_lerp, smootherstep, smoothstep},
};

pub struct SnapAimEvaluator;

impl SnapAimEvaluator {
    pub fn evaluate_diff_of<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
        with_slider_travel_distance: bool,
    ) -> f64 {
        let Some(osu_last) = curr.previous(0, diff_objects) else {
            return 0.0;
        };

        if curr.base.is_spinner() || curr.idx <= 1 || osu_last.base.is_spinner() {
            return 0.0;
        }

        const WIDE_ANGLE_MULTIPLIER: f64 = 9.67;
        const ACUTE_ANGLE_MULTIPLIER: f64 = 2.41;
        const SLIDER_MULTIPLIER: f64 = 1.5;
        const VELOCITY_CHANGE_MULTIPLIER: f64 = 0.9;
        const WIGGLE_MULTIPLIER: f64 = 1.02;

        let osu_last2 = curr.previous(2, diff_objects);

        let radius = f64::from(OsuDifficultyObject::NORMALIZED_RADIUS);
        let diameter = f64::from(OsuDifficultyObject::NORMALIZED_DIAMETER);

        let curr_dist = if with_slider_travel_distance {
            curr.lazy_jump_dist
        } else {
            curr.jump_dist
        };
        let mut curr_velocity = curr_dist / curr.adjusted_delta_time;

        if osu_last.base.is_slider() && with_slider_travel_distance {
            let slider_dist = osu_last.lazy_travel_dist + curr.lazy_jump_dist;
            curr_velocity = curr_velocity.max(slider_dist / curr.adjusted_delta_time);
        }

        let prev_dist = if with_slider_travel_distance {
            osu_last.lazy_jump_dist
        } else {
            osu_last.jump_dist
        };
        let prev_velocity = prev_dist / osu_last.adjusted_delta_time;

        let mut snap_diff = curr_velocity;
        snap_diff *= Self::vector_angle_repetition(curr, osu_last, diff_objects);

        if let Some((curr_angle, last_angle)) = curr.angle.zip(osu_last.angle) {
            let velocity_influence = curr_velocity.min(prev_velocity);

            let mut acute_angle_bonus = 0.0;
            if curr.adjusted_delta_time.max(osu_last.adjusted_delta_time)
                < 1.25 * curr.adjusted_delta_time.min(osu_last.adjusted_delta_time)
            {
                acute_angle_bonus = Self::calc_angle_acuteness(curr_angle);
                acute_angle_bonus *= 0.08
                    + 0.92
                        * (1.0
                            - acute_angle_bonus.min(Self::calc_angle_acuteness(last_angle).powi(3)));
                acute_angle_bonus *= velocity_influence
                    * smootherstep(
                        milliseconds_to_bpm(curr.adjusted_delta_time, Some(2)),
                        300.0,
                        400.0,
                    )
                    * smootherstep(curr_dist, 0.0, diameter * 2.0);
            }

            let mut wide_angle_bonus = Self::calc_angle_wideness(curr_angle);
            wide_angle_bonus *= 0.25
                + 0.75 * (1.0 - wide_angle_bonus.min(Self::calc_angle_wideness(last_angle).powi(3)));

            const WIDE_ANGLE_TIME_SCALE: f64 = 1.45;
            let mut wide_angle_curr_vel = curr_dist / curr.adjusted_delta_time.powf(WIDE_ANGLE_TIME_SCALE);
            let wide_angle_prev_vel = prev_dist / osu_last.adjusted_delta_time.powf(WIDE_ANGLE_TIME_SCALE);

            if osu_last.base.is_slider() && with_slider_travel_distance {
                let slider_dist = osu_last.lazy_travel_dist + curr.lazy_jump_dist;
                wide_angle_curr_vel = wide_angle_curr_vel
                    .max(slider_dist / curr.adjusted_delta_time.powf(WIDE_ANGLE_TIME_SCALE));
            }

            wide_angle_bonus *= wide_angle_curr_vel.min(wide_angle_prev_vel);

            if let Some(last2) = osu_last2 {
                let distance = (last2.base.stacked_pos() - osu_last.base.stacked_pos()).length();
                if distance < 1.0 {
                    wide_angle_bonus *= 1.0 - 0.55 * (1.0 - f64::from(distance));
                }
            }

            snap_diff += (acute_angle_bonus * ACUTE_ANGLE_MULTIPLIER)
                .max(wide_angle_bonus * WIDE_ANGLE_MULTIPLIER);

            let wiggle_bonus = velocity_influence
                * smootherstep(curr_dist, radius, diameter)
                * reverse_lerp(curr_dist, diameter * 3.0, diameter).powf(1.8)
                * smootherstep(curr_angle, 110.0_f64.to_radians(), 60.0_f64.to_radians())
                * smootherstep(prev_dist, radius, diameter)
                * reverse_lerp(prev_dist, diameter * 3.0, diameter).powf(1.8)
                * smootherstep(last_angle, 110.0_f64.to_radians(), 60.0_f64.to_radians());

            snap_diff += wiggle_bonus * WIGGLE_MULTIPLIER;
        }

        if prev_velocity.max(curr_velocity) != 0.0 {
            if with_slider_travel_distance {
                curr_velocity = curr_dist / curr.adjusted_delta_time;
            }

            let dist_ratio = smoothstep(
                (prev_velocity - curr_velocity).abs() / prev_velocity.max(curr_velocity),
                0.0,
                1.0,
            );

            let min_dt = curr.adjusted_delta_time.min(osu_last.adjusted_delta_time);
            let max_dt = curr.adjusted_delta_time.max(osu_last.adjusted_delta_time);

            let overlap_velocity_buff =
                (diameter * 1.25 / min_dt).min((prev_velocity - curr_velocity).abs());

            let mut velocity_change_bonus = overlap_velocity_buff * dist_ratio;
            velocity_change_bonus *= (min_dt / max_dt).powi(2);

            snap_diff += velocity_change_bonus * VELOCITY_CHANGE_MULTIPLIER;
        }

        if curr.base.is_slider() && with_slider_travel_distance {
            let slider_bonus = curr.travel_dist / curr.travel_time;
            snap_diff += if slider_bonus < 1.0 {
                slider_bonus
            } else {
                slider_bonus.powf(0.75)
            } * SLIDER_MULTIPLIER;
        }

        snap_diff *= curr.small_circle_bonus;
        snap_diff *= Self::high_bpm_bonus(curr.adjusted_delta_time);

        snap_diff
    }

    fn high_bpm_bonus(ms: f64) -> f64 {
        1.0 / (1.0 - 0.03_f64.powf((ms / 1000.0).powf(0.65)))
    }

    fn vector_angle_repetition<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        prev: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let Some((curr_angle, last_angle)) = curr.angle.zip(prev.angle) else {
            return 1.0;
        };

        const NOTE_LIMIT: usize = 6;
        const MAXIMUM_REPETITION_NERF: f64 = 0.15;
        const MAXIMUM_VECTOR_INFLUENCE: f64 = 0.5;

        let mut constant_angle_count = 0.0;

        for index in 0..NOTE_LIMIT {
            let Some(prev_obj) = curr.previous(index, diff_objects) else {
                break;
            };

            if curr.adjusted_delta_time.max(prev_obj.adjusted_delta_time)
                > 1.1 * curr.adjusted_delta_time.min(prev_obj.adjusted_delta_time)
            {
                break;
            }

            if let Some((prev_nva, curr_nva)) =
                prev_obj.normalized_vector_angle.zip(curr.normalized_vector_angle)
            {
                let angle_diff = (curr_nva - prev_nva).abs();
                constant_angle_count += (8.0 * 11.25_f64.to_radians().min(angle_diff)).cos();
            }
        }

        let vector_repetition = (0.5 / constant_angle_count).min(1.0).powi(2);

        let stack_factor = smootherstep(
            curr.lazy_jump_dist,
            0.0,
            f64::from(OsuDifficultyObject::NORMALIZED_DIAMETER),
        );

        let angle_diff_adjusted =
            (2.0 * 45.0_f64.to_radians().min((curr_angle - last_angle).abs() * stack_factor)).cos();

        let base_nerf =
            1.0 - MAXIMUM_REPETITION_NERF * Self::calc_angle_acuteness(last_angle) * angle_diff_adjusted;

        (base_nerf + (1.0 - base_nerf) * vector_repetition * MAXIMUM_VECTOR_INFLUENCE * stack_factor)
            .powi(2)
    }

    fn calc_angle_wideness(angle: f64) -> f64 {
        smoothstep(angle, 40.0_f64.to_radians(), 140.0_f64.to_radians())
    }

    pub fn calc_angle_acuteness(angle: f64) -> f64 {
        smoothstep(angle, 140.0_f64.to_radians(), 40.0_f64.to_radians())
    }
}
