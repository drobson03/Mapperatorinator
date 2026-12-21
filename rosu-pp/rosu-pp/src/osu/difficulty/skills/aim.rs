use crate::{
    GameMods,
    any::difficulty::{
        object::{HasStartTime, IDifficultyObject},
        skills::strain_decay,
    },
    osu::difficulty::{
        evaluators::{AgilityEvaluator, FlowAimEvaluator, SnapAimEvaluator},
        object::OsuDifficultyObject,
    },
    util::{
        difficulty::{logistic, logistic_exp, norm},
        float_ext::FloatExt,
    },
};

#[derive(Copy, Clone, Debug)]
pub struct StrainPeak {
    pub value: f64,
    pub section_length: f64,
}

impl StrainPeak {
    pub fn new(value: f64, section_length: f64) -> Self {
        Self {
            value,
            section_length: section_length.round_ties_even(),
        }
    }
}

pub struct Aim {
    include_sliders: bool,
    has_ap: bool,
    has_td: bool,
    has_rx: bool,
    attraction_strength: Option<f64>,

    current_strain: f64,
    current_section_peak: f64,
    current_section_begin: f64,
    current_section_end: f64,
    total_length: f64,

    strain_peaks: Vec<StrainPeak>,
    queued_strains: Vec<(f64, f64)>,
    object_difficulties: Vec<f64>,
    slider_strains: Vec<f64>,
}

impl Aim {
    const DECAY_WEIGHT: f64 = 0.9;
    const MAX_SECTION_LENGTH: f64 = 400.0;
    const MAX_STORED_LENGTH: f64 = 11.0 / (1.0 - Self::DECAY_WEIGHT);
    const STRAIN_DECAY_BASE: f64 = 0.2;

    pub fn new(mods: &GameMods, include_sliders: bool) -> Self {
        Self {
            include_sliders,
            has_ap: mods.ap(),
            has_td: mods.td(),
            has_rx: mods.rx(),
            attraction_strength: mods.attraction_strength(),
            current_strain: 0.0,
            current_section_peak: 0.0,
            current_section_begin: 0.0,
            current_section_end: 0.0,
            total_length: 0.0,
            strain_peaks: Vec::new(),
            queued_strains: Vec::new(),
            object_difficulties: Vec::new(),
            slider_strains: Vec::new(),
        }
    }

    pub fn process<'a>(
        &mut self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) {
        let strain = if curr.idx == 0 {
            self.current_section_begin = curr.start_time;
            self.current_section_end = self.current_section_begin + Self::MAX_SECTION_LENGTH;
            self.current_section_peak = self.strain_value_at(curr, objects);
            self.current_section_peak
        } else {
            self.backfill_peaks(curr, objects);

            let current_strain = self.strain_value_at(curr, objects);

            if current_strain > self.current_section_peak {
                self.queued_strains.clear();
                self.save_current_peak(curr.start_time - self.current_section_begin);

                self.current_section_begin = curr.start_time;
                self.current_section_end = self.current_section_begin + Self::MAX_SECTION_LENGTH;
                self.current_section_peak = current_strain;
            } else {
                while self
                    .queued_strains
                    .last()
                    .is_some_and(|&(val, _)| val < current_strain)
                {
                    self.queued_strains.pop();
                }
                self.queued_strains.push((current_strain, curr.start_time));
            }

            current_strain
        };

        self.object_difficulties.push(strain);
    }

    fn backfill_peaks<'a>(
        &mut self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) {
        while curr.start_time > self.current_section_end {
            self.save_current_peak(self.current_section_end - self.current_section_begin);
            self.current_section_begin = self.current_section_end;

            if !self.queued_strains.is_empty() {
                let (strain, start_time) = self.queued_strains.remove(0);
                self.current_section_end = start_time + Self::MAX_SECTION_LENGTH;
                self.current_section_peak =
                    self.calculate_initial_strain(self.current_section_begin, curr, objects);
                self.current_section_peak = self.current_section_peak.max(strain);
            } else {
                self.current_section_end = self.current_section_begin + Self::MAX_SECTION_LENGTH;
                self.current_section_peak =
                    self.calculate_initial_strain(self.current_section_begin, curr, objects);
            }
        }
    }

    fn insert_peak_sorted(peaks: &mut Vec<StrainPeak>, peak: StrainPeak) {
        let pos = peaks.partition_point(|p| p.value > peak.value);
        peaks.insert(pos, peak);
    }

    fn save_current_peak(&mut self, section_length: f64) {
        let peak = StrainPeak::new(self.current_section_peak, section_length);
        Self::insert_peak_sorted(&mut self.strain_peaks, peak);
        self.total_length += peak.section_length;

        while self.total_length > Self::MAX_STORED_LENGTH * Self::MAX_SECTION_LENGTH {
            if let Some(removed) = self.strain_peaks.pop() {
                self.total_length -= removed.section_length;
            } else {
                break;
            }
        }
    }

    fn calculate_initial_strain<'a>(
        &self,
        time: f64,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        let prev_start_time = curr.previous(0, objects).map_or(0.0, HasStartTime::start_time);
        self.current_strain * strain_decay(time - prev_start_time, Self::STRAIN_DECAY_BASE)
    }

    fn strain_value_at<'a>(
        &mut self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        if self.has_ap {
            return 0.0;
        }

        let decay = strain_decay(curr.adjusted_delta_time, Self::STRAIN_DECAY_BASE);

        self.current_strain *= decay;
        self.current_strain += self.calculate_adjusted_difficulty(curr, objects) * (1.0 - decay);

        if curr.base.is_slider() {
            self.slider_strains.push(self.current_strain);
        }

        self.current_strain
    }

    fn calculate_adjusted_difficulty<'a>(
        &self,
        curr: &'a OsuDifficultyObject<'a>,
        objects: &'a [OsuDifficultyObject<'a>],
    ) -> f64 {
        const SKILL_MULTIPLIER_SNAP: f64 = 70.9;
        const SKILL_MULTIPLIER_AGILITY: f64 = 2.35;
        const SKILL_MULTIPLIER_FLOW: f64 = 242.0;

        let snap_diff =
            SnapAimEvaluator::evaluate_diff_of(curr, objects, self.include_sliders)
                * SKILL_MULTIPLIER_SNAP;
        let agility_diff =
            AgilityEvaluator::evaluate_diff_of(curr, objects) * SKILL_MULTIPLIER_AGILITY;
        let flow_diff =
            FlowAimEvaluator::evaluate_diff_of(curr, objects, self.include_sliders)
                * SKILL_MULTIPLIER_FLOW;

        let mut total_diff = self.calculate_total_value(snap_diff, agility_diff, flow_diff);

        if let Some(strength) = self.attraction_strength {
            total_diff *= 1.0 - strength;
        }

        total_diff *= 0.985 + curr.overall_difficulty.max(0.0).powi(2) / 4000.0;

        total_diff
    }

    fn calculate_total_value(
        &self,
        mut snap_diff: f64,
        agility_diff: f64,
        mut flow_diff: f64,
    ) -> f64 {
        const SKILL_MULTIPLIER_TOTAL: f64 = 1.12;
        const COMBINED_SNAP_NORM_EXPONENT: f64 = 1.2;

        let mut combined_snap_diff = norm(COMBINED_SNAP_NORM_EXPONENT, [snap_diff, agility_diff]);

        let p_snap = Self::calculate_snap_flow_probability(flow_diff / combined_snap_diff);
        let p_flow = 1.0 - p_snap;

        if self.has_td {
            snap_diff = snap_diff.powf(0.89);
            combined_snap_diff = norm(COMBINED_SNAP_NORM_EXPONENT, [snap_diff, agility_diff]);
        }

        if self.has_rx {
            combined_snap_diff *= 0.75;
            flow_diff *= 0.6;
        }

        let total_diff = combined_snap_diff * p_snap + flow_diff * p_flow;
        total_diff * SKILL_MULTIPLIER_TOTAL
    }

    fn calculate_snap_flow_probability(ratio: f64) -> f64 {
        const K: f64 = 7.27;

        if FloatExt::eq(ratio, 0.0) {
            return 0.0;
        }
        if ratio.is_nan() {
            return 1.0;
        }

        logistic_exp(-K * ratio.ln(), None)
    }

    pub fn current_strain_peaks(&self) -> Vec<StrainPeak> {
        let mut peaks = self.strain_peaks.clone();
        if !self.object_difficulties.is_empty() {
            let final_peak = StrainPeak::new(
                self.current_section_peak,
                self.current_section_end - self.current_section_begin,
            );
            Self::insert_peak_sorted(&mut peaks, final_peak);
        }
        peaks
    }

    pub fn into_current_strain_peak_values(self) -> Vec<f64> {
        self.object_difficulties
    }

    pub fn get_difficult_sliders(&self) -> f64 {
        let Some(&max_slider_strain) = self
            .slider_strains
            .iter()
            .max_by(|a, b| a.total_cmp(b))
            .filter(|&&m| m > 0.0)
        else {
            return 0.0;
        };

        self.slider_strains
            .iter()
            .map(|&s| logistic(s / max_slider_strain, 0.5, 12.0, None))
            .sum()
    }

    pub fn count_top_weighted_strains(&self, difficulty_value: f64) -> f64 {
        if self.object_difficulties.is_empty() {
            return 0.0;
        }

        let consistent_top_strain = difficulty_value * (1.0 - Self::DECAY_WEIGHT);
        if FloatExt::eq(consistent_top_strain, 0.0) {
            return self.object_difficulties.len() as f64;
        }

        self.object_difficulties
            .iter()
            .map(|&s| logistic(s / consistent_top_strain, 0.88, 10.0, Some(1.1)))
            .sum()
    }

    pub fn count_top_weighted_sliders(&self, difficulty_value: f64) -> f64 {
        if self.slider_strains.is_empty() {
            return 0.0;
        }

        let consistent_top_strain = difficulty_value * (1.0 - Self::DECAY_WEIGHT);
        if FloatExt::eq(consistent_top_strain, 0.0) {
            return 0.0;
        }

        self.slider_strains
            .iter()
            .map(|&s| logistic(s / consistent_top_strain, 0.88, 10.0, Some(1.1)))
            .sum()
    }

    pub fn difficulty_value(&self) -> f64 {
        const REDUCED_SECTION_TIME: f64 = 4000.0;
        const REDUCED_STRAIN_BASELINE: f64 = 0.727;
        const CHUNK_SIZE: f64 = 20.0;

        let mut strains: Vec<StrainPeak> = self
            .current_strain_peaks()
            .into_iter()
            .filter(|p| p.value > 0.0)
            .collect();

        let mut time = 0.0;
        let mut skip_count = 0usize;

        while strains.len() > skip_count && time < REDUCED_SECTION_TIME {
            let strain = strains[skip_count];

            let mut added_time = 0.0;
            while added_time < strain.section_length {
                let t = ((time + added_time) / REDUCED_SECTION_TIME).clamp(0.0, 1.0);
                let scale = f64::lerp(1.0, 10.0, t).log10();
                let reduced_val = strain.value * f64::lerp(REDUCED_STRAIN_BASELINE, 1.0, scale);
                let len = CHUNK_SIZE.min(strain.section_length - added_time);
                strains.push(StrainPeak::new(reduced_val, len));
                added_time += CHUNK_SIZE;
            }

            time += strain.section_length;
            skip_count += 1;
        }

        let reduced = &mut strains[skip_count..];
        reduced.sort_unstable_by(|a, b| b.value.total_cmp(&a.value));

        let mut difficulty = 0.0;
        let mut acc_time = 0.0;

        for strain in reduced.iter() {
            let start_time = acc_time;
            let end_time = acc_time + strain.section_length / Self::MAX_SECTION_LENGTH;
            let weight =
                Self::DECAY_WEIGHT.powf(start_time) - Self::DECAY_WEIGHT.powf(end_time);
            difficulty += strain.value * weight;
            acc_time = end_time;
        }

        difficulty / (1.0 - Self::DECAY_WEIGHT)
    }

    pub fn difficulty_to_performance(difficulty: f64) -> f64 {
        4.0 * difficulty.powi(3)
    }
}
