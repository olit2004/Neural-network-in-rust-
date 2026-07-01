pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

pub fn relu_derivative(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let exp_values: Vec<f32> = logits
        .iter()
        .map(|&x| (x - max).exp())
        .collect();

    let sum: f32 = exp_values.iter().sum();

    exp_values
        .iter()
        .map(|&x| x / sum)
        .collect()
}


pub fn cross_entropy_loss(
    probabilities: &[f32],
    target: u8,
) -> f32 {
    let epsilon = 1e-10;

    -(probabilities[target as usize] + epsilon).ln()
}


