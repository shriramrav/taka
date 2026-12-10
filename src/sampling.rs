use rand::{
    distributions::{Distribution, WeightedIndex},
    Rng,
};

pub fn sample<R: Rng>(logits: &[f32], temperature: f32, rng: &mut R) -> usize {

    let (greedy, &max_logit) = logits
        .iter()
        .enumerate()
        .max_by(|&(_, &a), &(_, &b)| a.total_cmp(&b))
        .expect("expected at least one logit");

    if temperature == 0.0 {
        return greedy;
    }

    let weights = logits
        .iter()
        .map(|&logit| ((f64::from(logit) - f64::from(max_logit)) / f64::from(temperature)).exp());

    WeightedIndex::new(weights)
        .expect("expected valid sampling weights")
        .sample(rng)
}
