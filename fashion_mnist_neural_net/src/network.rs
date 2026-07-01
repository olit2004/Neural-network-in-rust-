
use crate::math::{relu, softmax, relu_derivative};
use rand::Rng;

#[derive(Clone, Copy)]
pub enum Activation {
    ReLU,
    Softmax,
}

pub struct Layer {
    pub weights: Vec<Vec<f32>>,
    pub biases: Vec<f32>,
    pub inputs: Vec<f32>,   // Store inputs for the backward pass later
    pub outputs: Vec<f32>,  // Store outputs for the backward pass later
    pub activation: Activation,
}

impl Layer {
    pub fn new(input_size: usize, output_size: usize, activation: Activation) -> Self {
        let mut rng = rand::thread_rng();
        // He Initialization for Uniform distribution: bound = sqrt(6.0 / input_size)
        let bound = (6.0 / input_size as f32).sqrt();
        
        let mut weights = vec![vec![0.0; input_size]; output_size];
        let biases = vec![0.0; output_size];
        
        for i in 0..output_size {
            for j in 0..input_size {
                weights[i][j] = rng.gen_range(-bound..bound);
            }
        }
        
        Self {
            weights,
            biases,
            inputs: Vec::new(),
            outputs: Vec::new(),
            activation,
        }
    }

    pub fn forward(&mut self, inputs: &[f32]) -> Vec<f32> {
        self.inputs = inputs.to_vec(); // Save for backprop
        
        let mut outputs = vec![0.0; self.biases.len()];
        
        // Matrix multiplication: Weights * Inputs + Biases
        for i in 0..self.weights.len() {
            let mut sum = self.biases[i];
            for j in 0..inputs.len() {
                sum += self.weights[i][j] * inputs[j];
            }
            outputs[i] = sum;
        }
        
        // Apply Activation
        match self.activation {
            Activation::ReLU => {
                for out in outputs.iter_mut() {
                    *out = relu(*out);
                }
            }
            Activation::Softmax => {
                outputs = softmax(&outputs);
            }
        }
        
        self.outputs = outputs.clone(); // Save for backprop
        outputs
    }

    pub fn backward(&mut self, output_gradients: &[f32], learning_rate: f32) -> Vec<f32> {
        let mut input_gradients = vec![0.0; self.inputs.len()];
        let mut grads = output_gradients.to_vec();
        
        // If this is a ReLU layer, multiply by the derivative of ReLU
        if let Activation::ReLU = self.activation {
            for i in 0..grads.len() {
                grads[i] *= relu_derivative(self.outputs[i]);
            }
        }
        
        // Calculate gradients to pass backwards to the previous layer
        for j in 0..self.inputs.len() {
            let mut sum = 0.0;
            for i in 0..self.weights.len() {
                sum += self.weights[i][j] * grads[i];
            }
            input_gradients[j] = sum;
        }
        
        // Update this layer's weights and biases
        for i in 0..self.weights.len() {
            for j in 0..self.inputs.len() {
                self.weights[i][j] -= learning_rate * grads[i] * self.inputs[j];
            }
            self.biases[i] -= learning_rate * grads[i];
        }
        
        input_gradients
    }

    pub fn save(&self, writer: &mut impl std::io::Write) -> std::io::Result<()> {
        for row in &self.weights {
            for &w in row {
                writer.write_all(&w.to_le_bytes())?;
            }
        }
        for &b in &self.biases {
            writer.write_all(&b.to_le_bytes())?;
        }
        Ok(())
    }


}

pub struct Network {
    pub layers: Vec<Layer>,
}

impl Network {
    pub fn new() -> Self {
        let hidden_layer = Layer::new(784, 128, Activation::ReLU);
        let output_layer = Layer::new(128, 10, Activation::Softmax);
        
        Self {
            layers: vec![hidden_layer, output_layer],
        }
    }

    pub fn forward(&mut self, inputs: &[f32]) -> Vec<f32> {
        let mut current_outputs = inputs.to_vec();
        for layer in self.layers.iter_mut() {
            current_outputs = layer.forward(&current_outputs);
        }
        current_outputs
    }

    pub fn backward(&mut self, targets: &[f32], learning_rate: f32) {
        // Output layer error (Softmax + CrossEntropy derivative is beautifully simple: prediction - target)
        let outputs = &self.layers.last().unwrap().outputs;
        let mut errors = vec![0.0; outputs.len()];
        for i in 0..outputs.len() {
            errors[i] = outputs[i] - targets[i];
        }
        
        // Backpropagate backwards through layers
        for layer in self.layers.iter_mut().rev() {
            errors = layer.backward(&errors, learning_rate);
        }
    }

    pub fn train(&mut self, inputs: &[f32], targets: &[f32], learning_rate: f32) {
        self.forward(inputs);
        self.backward(targets, learning_rate);
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        for layer in &self.layers {
            layer.save(&mut file)?;
        }
        Ok(())
    }


}
