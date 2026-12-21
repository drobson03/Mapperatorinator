use crate::{
    GameMods,
    any::difficulty::skills::strain_decay,
    osu::difficulty::{
        evaluators::{RhythmEvaluator, SpeedEvaluator},
        object::OsuDifficultyObject,
    },
    util::{difficulty::logistic, float_ext::FloatExt},
};

use super::harmonic_sum;

pub struct Speed {
    has_rx: bool,
    has_ap: bool,
    current_strain: f64,
    object_difficulties: Vec<f64>,
    slider_strains: Vec<f64>,
}

impl Speed {
    const SKILL_MULTIPLIER: f64 = 1.16;
    const STRAIN_DECAY_BASE: f64 = 0.3;
    const HARMONIC_SCALE: f64 = 20.0;
    const DECAY_EXPONENT: f64 = 0.9;

    pub fn new(mods: &GameMods) -> Self {
        Self {
            has_rx: mods.rx(),
            has_ap: mods.ap(),
            current_strain: 0.0,
            object_difficulties: Vec::new(),
            slider_strains: Vec::new(),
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
        if self.has_rx {
            return 0.0;
        }

        let decay = strain_decay(curr.adjusted_delta_time, Self::STRAIN_DECAY_BASE);

        self.current_strain *= decay;
        self.current_strain +=
            self.calculate_adjusted_difficulty(curr, objects) * (1.0 - decay) * Self::SKILL_MULTIPLIER;

        let current_rhythm = RhythmEvaluator::evaluate_diff_of(curr, objects);
        let total_strain = self.current_strain * current_rhythm;

        if curr.base.is_slider() {
            self.slider_strains.push(total_strain);
        }

        total_strain
    }

    fn calculate_adjusted_difficulty<'a>(
        &self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let mut diff = SpeedEvaluator::evaluate_diff_of(curr, objects);
        if self.has_ap {
            diff *= 0.5;
        }
        diff
    }

    pub fn difficulty_value_and_weight_sum(&self) -> (f64, f64) {
        harmonic_sum(
            &self.object_difficulties,
            Self::HARMONIC_SCALE,
            Self::DECAY_EXPONENT,
        )
    }

    pub fn relevant_object_count(&self) -> f64 {
        let Some(&max_strain) = self
            .object_difficulties
            .iter()
            .max_by(|a, b| a.total_cmp(b))
            .filter(|&&m| m > 0.0)
        else {
            return 0.0;
        };

        self.object_difficulties
            .iter()
            .map(|&s| logistic(s / max_strain, 0.5, 12.0, None))
            .sum()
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
            .map(|&d| logistic(d / consistent_top, 0.88, 10.0, Some(1.1)))
            .sum()
    }

    pub fn count_top_weighted_sliders(&self, difficulty_value: f64, weight_sum: f64) -> f64 {
        if self.slider_strains.is_empty() || FloatExt::eq(weight_sum, 0.0) {
            return 0.0;
        }

        let consistent_top = difficulty_value / weight_sum;
        if FloatExt::eq(consistent_top, 0.0) {
            return 0.0;
        }

        self.slider_strains
            .iter()
            .map(|&s| logistic(s / consistent_top, 0.88, 10.0, Some(1.1)))
            .sum()
    }

    pub fn into_object_difficulties(self) -> Vec<f64> {
        self.object_difficulties
    }
}
