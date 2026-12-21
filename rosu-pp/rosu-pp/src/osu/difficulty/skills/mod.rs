use crate::{any::difficulty::skills::StrainSkill, model::mods::GameMods};

use self::{aim::Aim, flashlight::Flashlight, reading::Reading, speed::Speed};

use super::{object::OsuDifficultyObject, scaling_factor::ScalingFactor};

pub mod aim;
pub mod flashlight;
pub mod reading;
pub mod speed;

pub struct OsuSkills {
    pub aim: Aim,
    pub aim_no_sliders: Aim,
    pub speed: Speed,
    pub reading: Reading,
    pub flashlight: Option<Flashlight>,
}

impl OsuSkills {
    pub fn new(mods: &GameMods, scaling_factor: &ScalingFactor) -> Self {
        let aim = Aim::new(mods, true);
        let aim_no_sliders = Aim::new(mods, false);
        let speed = Speed::new(mods);
        let reading = Reading::new(mods);
        let flashlight = if mods.fl() {
            Some(Flashlight::new(mods, scaling_factor.radius))
        } else {
            None
        };

        Self {
            aim,
            aim_no_sliders,
            speed,
            reading,
            flashlight,
        }
    }

    pub fn process(&mut self, curr: &OsuDifficultyObject<'_>, objects: &[OsuDifficultyObject<'_>]) {
        self.aim.process(curr, objects);
        self.aim_no_sliders.process(curr, objects);
        self.speed.process(curr, objects);
        self.reading.process(curr, objects);
        if let Some(ref mut fl) = self.flashlight {
            fl.process(curr, objects);
        }
    }
}

pub fn harmonic_difficulty_to_performance(difficulty: f64) -> f64 {
    4.0 * difficulty.powi(3)
}

pub fn harmonic_sum(
    difficulties: &[f64],
    harmonic_scale: f64,
    decay_exponent: f64,
) -> (f64, f64) {
    if difficulties.is_empty() {
        return (0.0, 0.0);
    }

    let mut positive: Vec<f64> = difficulties.iter().copied().filter(|&v| v > 0.0).collect();
    positive.sort_unstable_by(|a, b| b.total_cmp(a));

    let mut difficulty = 0.0;
    let mut weight_sum = 0.0;

    for (index, obj) in positive.into_iter().enumerate() {
        let idx = index as f64;
        let h = harmonic_scale / (1.0 + idx);
        let weight = (1.0 + h) / (idx.powf(decay_exponent) + 1.0 + h);
        weight_sum += weight;
        difficulty += obj * weight;
    }

    (difficulty, weight_sum)
}
