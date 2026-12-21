use crate::{
    any::difficulty::object::IDifficultyObject,
    osu::difficulty::object::OsuDifficultyObject,
    util::difficulty::{bpm_to_milliseconds, milliseconds_to_bpm},
};

pub struct SpeedEvaluator;

impl SpeedEvaluator {
    pub fn evaluate_diff_of<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        if curr.base.is_spinner() {
            return 0.0;
        }

        const MIN_SPEED_BONUS: f64 = 200.0;
        const SPEED_BALANCING_FACTOR: f64 = 40.0;

        let mut strain_time = curr.adjusted_delta_time;
        let double_tap_feasibility =
            1.0 - curr.calculate_double_tap_feasibility(curr.next(0, diff_objects));

        strain_time /= ((strain_time / curr.hit_window_great) / 0.93).clamp(0.92, 1.0);

        let mut speed_bonus = 0.0;
        if milliseconds_to_bpm(strain_time, None) > MIN_SPEED_BONUS {
            speed_bonus = 0.75
                * ((bpm_to_milliseconds(MIN_SPEED_BONUS, None) - strain_time)
                    / SPEED_BALANCING_FACTOR)
                    .powi(2);
        }

        let mut speed_diff = (1.0 + speed_bonus) * 1000.0 / strain_time;
        speed_diff *= Self::high_bpm_bonus(curr.adjusted_delta_time);

        speed_diff * double_tap_feasibility
    }

    fn high_bpm_bonus(ms: f64) -> f64 {
        1.0 / (1.0 - 0.3_f64.powf(ms / 1000.0))
    }
}
