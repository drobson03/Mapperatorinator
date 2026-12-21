use crate::{
    GameMods,
    any::difficulty::skills::strain_decay,
    osu::difficulty::{evaluators::ReadingEvaluator, object::OsuDifficultyObject},
    util::{difficulty::logistic, float_ext::FloatExt},
};

use super::harmonic_sum;

pub struct Reading {
    has_hidden_mod: bool,
    has_td: bool,
    has_rx: bool,
    has_ap: bool,
    attraction_strength: Option<f64>,

    current_strain: f64,
    reduced_note_count: f64,
    reduced_duration: Option<f64>,
    object_difficulties: Vec<f64>,
}

impl Reading {
    const SKILL_MULTIPLIER: f64 = 2.5;
    const REDUCED_DIFFICULTY_DURATION: f64 = 60.0 * 1000.0;
    const STRAIN_DECAY_BASE: f64 = 0.8;
    const HARMONIC_SCALE: f64 = 1.0;
    const DECAY_EXPONENT: f64 = 0.9;

    pub fn new(mods: &GameMods) -> Self {
        let has_hidden_mod =
            mods.hd() && !mods.hd_only_fade_approach_circles().unwrap_or(false);

        Self {
            has_hidden_mod,
            has_td: mods.td(),
            has_rx: mods.rx(),
            has_ap: mods.ap(),
            attraction_strength: mods.attraction_strength(),
            current_strain: 0.0,
            reduced_note_count: 0.0,
            reduced_duration: None,
            object_difficulties: Vec::new(),
        }
    }

    pub fn process<'a>(
        &mut self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) {
        let diff = self.object_difficulty_of(curr, objects);
        self.object_difficulties.push(diff);
    }

    fn object_difficulty_of<'a>(
        &mut self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let decay = strain_decay(curr.delta_time, Self::STRAIN_DECAY_BASE);

        self.current_strain *= decay;
        self.current_strain +=
            self.calculate_adjusted_difficulty(curr, objects) * (1.0 - decay) * Self::SKILL_MULTIPLIER;

        let reduced_duration = *self
            .reduced_duration
            .get_or_insert(curr.start_time + Self::REDUCED_DIFFICULTY_DURATION);

        if curr.start_time <= reduced_duration {
            self.reduced_note_count += 1.0;
        }

        self.current_strain
    }

    fn calculate_adjusted_difficulty<'a>(
        &self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let mut diff = ReadingEvaluator::evaluate_diff_of(curr, objects, self.has_hidden_mod);

        if self.has_td {
            diff = diff.powf(0.89);
        }

        if let Some(strength) = self.attraction_strength {
            diff *= 1.0 - strength;
        }

        if self.has_rx {
            diff *= 0.4;
        }

        if self.has_ap {
            diff *= 0.1;
        }

        diff *= 0.825 + curr.overall_difficulty.max(0.0).powf(2.2) / 1125.0;

        diff
    }

    pub fn difficulty_value_and_weight_sum(&self) -> (f64, f64) {
        if self.object_difficulties.is_empty() {
            return (0.0, 0.0);
        }

        let mut transformed: Vec<f64> = self
            .object_difficulties
            .iter()
            .copied()
            .filter(|&v| v > 0.0)
            .collect();

        if self.reduced_note_count > 0.0 {
            let count = transformed.len().min(self.reduced_note_count as usize);
            for (i, val) in transformed.iter_mut().take(count).enumerate() {
                let t = (i as f64 / self.reduced_note_count).clamp(0.0, 1.0);
                let scale = f64::lerp(1.0, 10.0, t).log10();
                *val *= f64::lerp(0.0, 1.0, scale);
            }
        }

        harmonic_sum(&transformed, Self::HARMONIC_SCALE, Self::DECAY_EXPONENT)
    }

    pub fn count_top_weighted_object_difficulties(
        &self,
        difficulty_value: f64,
        weight_sum: f64,
    ) -> f64 {
        if self.object_difficulties.is_empty() || FloatExt::eq(weight_sum, 0.0) {
            return 0.0;
        }

        let consistent_top = difficulty_value / weight_sum;
        if FloatExt::eq(consistent_top, 0.0) {
            return 0.0;
        }

        self.object_difficulties
            .iter()
            .map(|&d| logistic(d / consistent_top, 1.15, 5.0, Some(1.1)))
            .sum()
    }

    pub fn into_object_difficulties(self) -> Vec<f64> {
        self.object_difficulties
    }
}
