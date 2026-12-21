use crate::{
    GameMods,
    any::difficulty::{
        object::{HasStartTime, IDifficultyObject},
        skills::{StrainSkill, strain_decay},
    },
    osu::difficulty::{evaluators::FlashlightEvaluator, object::OsuDifficultyObject},
    util::{difficulty::reverse_lerp, traits::IEnumerable},
};

define_skill! {
    pub struct Flashlight: StrainSkill => [OsuDifficultyObject<'a>][OsuDifficultyObject<'a>] {
        current_strain: f64,
        has_fl: bool,
        has_td: bool,
        has_rx: bool,
        has_ap: bool,
        attraction_strength: Option<f64>,
        deflate_start_scale: Option<f64>,
        evaluator: FlashlightEvaluator,
    }

    pub fn new(mods: &GameMods, radius: f64) -> Self {
        let scaling_factor = 52.0 / radius;
        let has_hd = mods.hd();
        let hd_fades_objects = has_hd && !mods.hd_only_fade_approach_circles().unwrap_or(false);

        Self {
            current_strain: 0.0,
            has_fl: mods.fl(),
            has_td: mods.td(),
            has_rx: mods.rx(),
            has_ap: mods.ap(),
            attraction_strength: mods.attraction_strength(),
            deflate_start_scale: mods.deflate_start_scale(),
            evaluator: FlashlightEvaluator::new(scaling_factor, has_hd, hd_fades_objects),
        }
    }
}

impl Flashlight {
    const SKILL_MULTIPLIER: f64 = 0.058;
    const STRAIN_DECAY_BASE: f64 = 0.15;

    fn calculate_initial_strain(
        &mut self,
        time: f64,
        curr: &OsuDifficultyObject<'_>,
        objects: &[OsuDifficultyObject<'_>],
    ) -> f64 {
        let prev_start_time = curr
            .previous(0, objects)
            .map_or(0.0, HasStartTime::start_time);

        self.current_strain * strain_decay(time - prev_start_time, Self::STRAIN_DECAY_BASE)
    }

    fn strain_value_at(
        &mut self,
        curr: &OsuDifficultyObject<'_>,
        objects: &[OsuDifficultyObject<'_>],
    ) -> f64 {
        if !self.has_fl {
            return 0.0;
        }

        self.current_strain *= strain_decay(curr.delta_time, Self::STRAIN_DECAY_BASE);
        self.current_strain +=
            self.calculate_adjusted_difficulty(curr, objects) * Self::SKILL_MULTIPLIER;

        self.current_strain
    }

    fn calculate_adjusted_difficulty(
        &self,
        curr: &OsuDifficultyObject<'_>,
        objects: &[OsuDifficultyObject<'_>],
    ) -> f64 {
        let mut diff = self.evaluator.evaluate_diff_of(curr, objects);

        if self.has_td {
            diff = diff.powf(0.9);
        }

        if let Some(strength) = self.attraction_strength {
            diff *= 1.0 - strength;
        }

        if let Some(start_scale) = self.deflate_start_scale {
            diff *= reverse_lerp(start_scale, 11.0, 1.0).clamp(0.1, 1.0);
        }

        if self.has_rx {
            diff *= 0.7;
        }

        if self.has_ap {
            diff *= 0.4;
        }

        diff *= 0.985 + curr.overall_difficulty.max(0.0).powi(2) / 4000.0;

        diff
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "function definition needs to stay in-sync with `StrainSkill::difficulty_value`"
    )]
    fn difficulty_value(current_strain_peaks: Vec<f64>) -> f64 {
        current_strain_peaks.cs_sum()
    }

    pub fn scaled_difficulty_value(&self, total_objects: u32) -> f64 {
        let mut sum = self.cloned_difficulty_value();
        let n = f64::from(total_objects);

        sum *= 0.7
            + 0.1 * (n / 200.0).min(1.0)
            + if total_objects > 200 {
                0.2 * ((n - 200.0) / 200.0).min(1.0)
            } else {
                0.0
            };

        sum
    }

    pub fn difficulty_to_performance(difficulty: f64) -> f64 {
        25.0 * difficulty.powi(2)
    }
}
