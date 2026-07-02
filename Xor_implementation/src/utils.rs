
// activation function 
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// derivative of activation function
pub fn sigmoid_derivative(output: f32) -> f32 {
    output * (1.0 - output)
}


// calculates  loss 
pub fn mean_square_loss(predictions: &[f32], targets: &[f32]) -> f32 {
    if predictions.len() != targets.len() {
        println!("Predictions and targets must have the same length.");
    }
    predictions
        .iter()
        .zip(targets.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum::<f32>()
        / predictions.len() as f32
}


// calculates dot product 
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        println!("Vectors must be of the same length for dot product.");
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}







#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        
        let result = dot_product(&a, &b);
        assert_eq!(result, 32.0);
    }

    #[test]
    fn test_sigmoid() {
        let result = sigmoid(0.0);
       
        assert_eq!(result, 0.5);
    }

    #[test]
    fn test_sigmoid_derivative() {
     
        let result = sigmoid_derivative(0.5);
        assert_eq!(result, 0.25);
    }

    #[test]
    fn test_mean_square_loss() {
        let predictions = vec![0.0, 1.0];
        let targets = vec![1.0, 1.0];
        
        let result = mean_square_loss(&predictions, &targets);
        assert_eq!(result, 0.5);
    }
}
