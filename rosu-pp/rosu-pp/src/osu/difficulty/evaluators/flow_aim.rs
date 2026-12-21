use crate::{
    any::difficulty::object::IDifficultyObject,
    osu::difficulty::object::OsuDifficultyObject,
    util::difficulty::{smootherstep, smoothstep},
};

use super::SnapAimEvaluator;

pub struct FlowAimEvaluator;

impl FlowAimEvaluator {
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

        const VELOCITY_CHANGE_MULTIPLIER: f64 = 0.52;

        let Some(osu_last_last) = curr.previous(1, diff_objects) else {
            return 0.0;
        };

        let curr_dist = if with_slider_travel_distance {
            curr.lazy_jump_dist
        } else {
            curr.jump_dist
        };
        let prev_dist = if with_slider_travel_distance {
            osu_last.lazy_jump_dist
        } else {
            osu_last.jump_dist
        };

        let mut curr_velocity = curr_dist / curr.adjusted_delta_time;

        if osu_last.base.is_slider() && with_slider_travel_distance {
            let slider_dist = osu_last.lazy_travel_dist + curr.lazy_jump_dist;
            curr_velocity = curr_velocity.max(slider_dist / curr.adjusted_delta_time);
        }

        let prev_velocity = prev_dist / osu_last.adjusted_delta_time;

        let mut flow_diff = curr_velocity;
        flow_diff *= curr.small_circle_bonus.sqrt();

        // Rhythm changes are harder to flow
        let max_dt = curr.adjusted_delta_time.max(osu_last.adjusted_delta_time);
        let min_dt = curr.adjusted_delta_time.min(osu_last.adjusted_delta_time);
        flow_diff *= 1.0 + ((max_dt - min_dt) / 50.0).powi(4).min(0.25);

        if let Some((curr_angle, last_angle)) = curr.angle.zip(osu_last.angle) {
            let angle_diff = (curr_angle - last_angle).abs();
            let angle_diff_adj = (angle_diff / 2.0).sin() * 180.0;
            let angular_velocity = angle_diff_adj / (curr.adjusted_delta_time * 0.1);
            flow_diff *= 0.8 + (angular_velocity / 270.0).sqrt();
        }

        let mut overlapped_notes_weight = 1.0;

        if curr.idx > 2 {
            let o1 = Self::calculate_overlap_factor(curr, osu_last);
            let o2 = Self::calculate_overlap_factor(curr, osu_last_last);
            let o3 = Self::calculate_overlap_factor(osu_last, osu_last_last);
            overlapped_notes_weight = 1.0 - o1 * o2 * o3;
        }

        if let Some(curr_angle) = curr.angle {
            flow_diff += curr_velocity
                * SnapAimEvaluator::calc_angle_acuteness(curr_angle)
                * overlapped_notes_weight;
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

            let overlap_velocity_buff = (f64::from(OsuDifficultyObject::NORMALIZED_DIAMETER)
                * 1.25
                / min_dt)
                .min((prev_velocity - curr_velocity).abs());

            flow_diff += overlap_velocity_buff
                * dist_ratio
                * overlapped_notes_weight
                * VELOCITY_CHANGE_MULTIPLIER;
        }

        if curr.base.is_slider() && with_slider_travel_distance {
            flow_diff += curr.travel_dist / curr.travel_time;
        }

        flow_diff = flow_diff.powf(1.45);

        flow_diff * smootherstep(curr_dist, 0.0, f64::from(OsuDifficultyObject::NORMALIZED_RADIUS))
    }

    fn calculate_overlap_factor(first: &OsuDifficultyObject, second: &OsuDifficultyObject) -> f64 {
        let radius = first.radius;
        let distance = f64::from((first.base.stacked_pos() - second.base.stacked_pos()).length());
        (1.0 - ((distance - radius).max(0.0) / radius).powi(2)).clamp(0.0, 1.0)
    }
}
