use std::cmp;

use crate::{
    any::difficulty::object::IDifficultyObject,
    osu::difficulty::object::OsuDifficultyObject,
    util::difficulty::{logistic, reverse_lerp, smoothstep_bell_curve_unit},
};

pub struct RhythmEvaluator;

impl RhythmEvaluator {
    pub fn evaluate_diff_of<'a>(
        curr: &'a OsuDifficultyObject<'a>,
        diff_objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        if curr.base.is_spinner() {
            return 0.0;
        }

        const HISTORY_TIME_MAX: f64 = 5.0 * 1000.0;
        const HISTORY_OBJECTS_MAX: usize = 32;
        const RHYTHM_OVERALL_MULTIPLIER: f64 = 0.95;

        let mut rhythm_complexity_sum = 0.0;
        let delta_difference_epsilon = curr.hit_window_great * 0.3;

        let mut island = Island::new(i32::MAX);
        let mut previous_island = Island::new(i32::MAX);
        let mut islands: Vec<Island> = Vec::new();

        let mut start_difficulty = 0.0;
        let mut first_delta_switch = false;

        let historical_note_count = cmp::min(curr.idx, HISTORY_OBJECTS_MAX);
        let mut rhythm_start = 0usize;

        while rhythm_start + 2 < historical_note_count {
            let Some(prev) = curr.previous(rhythm_start, diff_objects) else {
                break;
            };
            if curr.start_time - prev.start_time >= HISTORY_TIME_MAX {
                break;
            }
            rhythm_start += 1;
        }

        let Some(mut prev_obj) = curr.previous(rhythm_start, diff_objects) else {
            return 1.0;
        };
        let mut prev_prev_obj = curr.previous(rhythm_start + 1, diff_objects);

        for i in (1..=rhythm_start).rev() {
            let Some(curr_obj) = curr.previous(i - 1, diff_objects) else {
                continue;
            };

            if curr_obj.base.is_spinner() {
                continue;
            }

            let time_decay = (HISTORY_TIME_MAX - (curr.start_time - curr_obj.start_time)) / HISTORY_TIME_MAX;
            let note_decay = (historical_note_count - i) as f64 / historical_note_count as f64;
            let curr_historical_decay = note_decay.min(time_decay);

            const DELTA_MIN_VALUE: f64 = 1e-7;

            let curr_delta = curr_obj.delta_time.max(DELTA_MIN_VALUE);
            let prev_delta = prev_obj.delta_time.max(DELTA_MIN_VALUE);

            let delta_diff = (prev_delta - curr_delta).abs();

            if island.delta == i32::MAX {
                island = Island::new(curr_delta as i32);
            }

            let delta_diff_ratio = prev_delta.max(curr_delta) / prev_delta.min(curr_delta);
            let diff_multiplier = (2.0 - delta_diff_ratio / 8.0).clamp(0.0, 1.0);
            let window_penalty =
                ((delta_diff - delta_difference_epsilon) / delta_difference_epsilon).clamp(0.0, 1.0);

            let mut effective_diff =
                Self::get_effective_difficulty(delta_diff_ratio) * window_penalty * diff_multiplier;

            if prev_obj.base.is_slider() {
                let slider_lazy_end_delta = curr_obj.min_jump_time;
                let slider_lazy_ratio =
                    slider_lazy_end_delta.max(curr_delta) / slider_lazy_end_delta.min(curr_delta);

                let slider_real_end_delta = curr_obj.last_object_end_delta_time;
                let slider_real_ratio =
                    slider_real_end_delta.max(curr_delta) / slider_real_end_delta.min(curr_delta);

                let slider_effective_diff = Self::get_effective_difficulty(slider_lazy_ratio)
                    .min(Self::get_effective_difficulty(slider_real_ratio));
                effective_diff = slider_effective_diff.min(effective_diff);
            }

            if delta_diff < delta_difference_epsilon {
                island.add_delta(curr_delta as i32);
            }

            if first_delta_switch {
                if delta_diff > delta_difference_epsilon {
                    if curr_obj.base.is_slider() {
                        effective_diff *= 0.5;
                    }

                    if island.is_similar_polarity(&previous_island, delta_difference_epsilon) {
                        effective_diff *= 0.5;
                    }

                    if let Some(pp) = prev_prev_obj
                        && pp.delta_time.max(DELTA_MIN_VALUE) > prev_delta + delta_difference_epsilon
                        && prev_delta > curr_delta + delta_difference_epsilon
                    {
                        effective_diff *= 0.125;
                    }

                    if previous_island.delta_count == island.delta_count {
                        effective_diff *= 0.5;
                    }

                    let is_speeding_up = prev_delta > curr_delta + delta_difference_epsilon;
                    if is_speeding_up {
                        effective_diff *= 0.65;
                    }

                    let mut found = false;
                    for existing in &mut islands {
                        if existing.almost_equals(&island, delta_difference_epsilon) {
                            if previous_island.almost_equals(&island, delta_difference_epsilon) {
                                existing.occurrences += 1;
                            }

                            let power =
                                logistic(f64::from(island.delta), 58.33, 0.24, Some(2.75));
                            let occ = f64::from(existing.occurrences);
                            effective_diff *= (3.0 / occ).min((1.0 / occ).powf(power));

                            found = true;
                            break;
                        }
                    }

                    if !found && island.delta_count > 0 {
                        islands.push(island);
                    }

                    effective_diff *= 1.0 - prev_obj.calculate_double_tap_feasibility(Some(curr_obj)) * 0.75;

                    if island.delta_count > 1 {
                        rhythm_complexity_sum +=
                            (effective_diff * start_difficulty).sqrt() * curr_historical_decay;
                    } else {
                        rhythm_complexity_sum += 0.7 * curr_historical_decay;
                    }

                    start_difficulty = effective_diff;

                    if prev_delta + delta_difference_epsilon < curr_delta {
                        first_delta_switch = false;
                    }

                    previous_island = island;
                    island = Island::new(curr_delta as i32);
                }
            } else if prev_delta > curr_delta + delta_difference_epsilon {
                first_delta_switch = true;

                if curr_obj.base.is_slider() {
                    effective_diff *= 0.6;
                }

                if prev_obj.base.is_slider() {
                    effective_diff *= 0.6;
                }

                start_difficulty = effective_diff;
                island = Island::new(curr_delta as i32);
            }

            prev_prev_obj = Some(prev_obj);
            prev_obj = curr_obj;
        }

        rhythm_complexity_sum *= reverse_lerp(f64::from(island.delta_count), 22.0, 3.0);

        (4.0 + rhythm_complexity_sum * RHYTHM_OVERALL_MULTIPLIER).sqrt() / 2.0
    }

    fn get_effective_difficulty(delta_diff_ratio: f64) -> f64 {
        const RHYTHM_RATIO_DIFFICULTY_MULTIPLIER: f64 = 26.0;

        let frac = delta_diff_ratio - delta_diff_ratio.trunc();
        1.0 + RHYTHM_RATIO_DIFFICULTY_MULTIPLIER * smoothstep_bell_curve_unit(frac).min(0.5)
    }
}

#[derive(Copy, Clone)]
struct Island {
    delta: i32,
    delta_count: i32,
    occurrences: i32,
}

impl Island {
    fn new(delta: i32) -> Self {
        Self {
            delta: delta.max(OsuDifficultyObject::MIN_DELTA_TIME as i32),
            delta_count: 1,
            occurrences: 1,
        }
    }

    fn add_delta(&mut self, delta: i32) {
        if self.delta == i32::MAX {
            self.delta = delta.max(OsuDifficultyObject::MIN_DELTA_TIME as i32);
        }
        self.delta_count += 1;
    }

    fn is_similar_polarity(&self, other: &Self, epsilon: f64) -> bool {
        if self.delta_count <= 1 || other.delta_count <= 1 {
            return false;
        }
        f64::from((self.delta - other.delta).abs()) < epsilon
            && self.delta_count % 2 == other.delta_count % 2
    }

    fn almost_equals(&self, other: &Self, epsilon: f64) -> bool {
        f64::from((self.delta - other.delta).abs()) < epsilon
            && self.delta_count == other.delta_count
    }
}
