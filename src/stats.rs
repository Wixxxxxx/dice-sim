//! Just enough statistics to say whether six counts match a prediction.

/// Pearson's chi-squared of `counts` against probabilities `p`.
pub fn chi_squared(counts: &[u64; 6], p: &[f64; 6]) -> f64 {
    let n = counts.iter().sum::<u64>() as f64;
    counts
        .iter()
        .zip(p)
        .map(|(&c, p)| (c as f64 - n * p).powi(2) / (n * p))
        .sum()
}

/// Probability of a chi-squared at least this large by chance alone, with four
/// degrees of freedom: six faces, less the total, less one fitted parameter.
pub fn p_value_one_fitted(chi2: f64) -> f64 {
    let x = chi2.max(0.0);
    (-0.5 * x).exp() * (1.0 + 0.5 * x)
}

/// Probability of a chi-squared at least this large by chance alone, with the
/// five degrees of freedom of a six-sided die.
pub fn p_value(chi2: f64) -> f64 {
    let x = chi2.max(0.0);
    erfc((0.5 * x).sqrt())
        + (2.0 * x / std::f64::consts::PI).sqrt() * (-0.5 * x).exp() * (1.0 + x / 3.0)
}

/// Complementary error function for x >= 0, to about 1e-7 (Numerical Recipes).
fn erfc(x: f64) -> f64 {
    const C: [f64; 10] = [
        -1.26551223,
        1.00002368,
        0.37409196,
        0.09678418,
        -0.18628806,
        0.27886807,
        -1.13520398,
        1.48851587,
        -0.82215223,
        0.17087277,
    ];
    let t = 1.0 / (1.0 + 0.5 * x);
    t * (-x * x + C.iter().rev().fold(0.0, |acc, c| acc * t + c)).exp()
}

/// Observed frequencies.
pub fn frequencies(counts: &[u64; 6]) -> [f64; 6] {
    let n = counts.iter().sum::<u64>().max(1) as f64;
    counts.map(|c| c as f64 / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p_values_match_the_tables() {
        for (x, p) in [(0.0, 1.0), (4.351, 0.5), (11.070, 0.05), (15.086, 0.01)] {
            assert!((p_value(x) - p).abs() < 1e-4, "{x}: {}", p_value(x));
        }
        assert!((p_value_one_fitted(9.488) - 0.05).abs() < 1e-4);
    }
}
