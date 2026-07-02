// import library for random value generation 
use rand::Rng;
use crate::utils::{dot_product, sigmoid, sigmoid_derivative}; // import utility function from utility file

struct Layer {
    weights: Vec<Vec<f32>>,
    biases: Vec<f32>,
    inputs: Vec<f32>,
    outputs: Vec<f32>,
}

impl Layer {
    fn new(input_size: usize, output_size: usize) -> Self {
        let mut rng = rand::thread_rng();

        let weights: Vec<Vec<f32>> = (0..output_size)
            .map(|_| {
                (0..input_size)
                    .map(|_| rng.gen_range(-1.0f32..1.0f32))
                    .collect()
            })
            .collect();

        let biases: Vec<f32> = (0..output_size)
            .map(|_| rng.gen_range(-1.0f32..1.0f32))
            .collect();

        Layer {
            weights,
            biases,
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    fn forward(&mut self, inputs: &[f32]) -> Vec<f32> {
        self.inputs = inputs.to_vec();
        self.outputs = self
            .weights
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let z: f32 = dot_product(row, inputs) + self.biases[i];
                sigmoid(z)
            })
            .collect();
        self.outputs.clone()  // returns copy of the out put 
    }

    fn backward(&mut self, errors: &[f32], learning_rate: f32) -> Vec<f32> {
        let gradients: Vec<f32> = self
            .outputs
            .iter()
            .zip(errors.iter())
            .map(|(output, error)| error * sigmoid_derivative(*output))
            .collect();

        for (i, grad) in gradients.iter().enumerate() {
            for j in 0..self.inputs.len() {
                self.weights[i][j] -= learning_rate * grad * self.inputs[j];
            }
            self.biases[i] -= learning_rate * grad;
        }

        (0..self.inputs.len())
            .map(|j| {
                self.weights
                    .iter()
                    .enumerate()
                    .map(|(i, row)| row[j] * gradients[i])
                    .sum()
            })
            .collect()
    }
}

pub struct Network {
    layers: Vec<Layer>,
}

impl Network {
    pub fn new(sizes: &[usize]) -> Self {
        let mut layers = Vec::new();
        for i in 0..sizes.len() - 1 {
            layers.push(Layer::new(sizes[i], sizes[i + 1]));
        }
        Network { layers }
    }

    pub fn forward(&mut self, inputs: &[f32]) -> Vec<f32> {
        let mut current = inputs.to_vec();
        for layer in self.layers.iter_mut() {
            current = layer.forward(&current);
        }
        current
    }

    pub fn backward(&mut self, targets: &[f32], learning_rate: f32) {
        let mut errors: Vec<f32> = self
            .layers
            .last()
            .unwrap()
            .outputs
            .iter()
            .zip(targets.iter())
            .map(|(o, t)| o - t)
            .collect();

        for layer in self.layers.iter_mut().rev() {
            errors = layer.backward(&errors, learning_rate);
        }
    }

    pub fn train(&mut self, inputs: &[f32], targets: &[f32], learning_rate: f32) {
        self.forward(inputs);
        self.backward(targets, learning_rate);
    }
}
