mod network;
mod utils;

use crate::network::Network;
use crate::utils::mean_square_loss;

fn main() {
    let mut net = Network::new(&[2, 2, 1]); // 2 inputs, 2 hidden, 1 output

    let inputs = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let targets = vec![
        vec![0.0],
        vec![1.0],
        vec![1.0],
        vec![0.0],
    ];

    for epoch in 0..10000 {
        for (x, y) in inputs.iter().zip(targets.iter()) {
            net.train(x, y, 0.1);
        }
        if epoch % 1000 == 0 {
            let loss = inputs.iter().zip(targets.iter())
                .map(|(x, y)| mean_square_loss(&net.forward(x), y))
                .sum::<f32>() / inputs.len() as f32;
            println!("Epoch {}: Loss = {}", epoch, loss);
        }
    }

  println!("\nXOR evaluation:");
    let mut pass_count = 0;
    for (x, y) in inputs.iter().zip(targets.iter()) {
        let out = net.forward(x);
        let predicted = out[0];
        let expected = y[0];
        let passed = (predicted - expected).abs() < 0.25;
        if passed {
            pass_count += 1;
        }
        println!(
            "Input: {:?}, Expected: {:.1}, Output: {:.4} -> {}",
            x,
            expected,
            predicted,
            if passed { "PASS" } else { "FAIL" }
        );
    }
    println!("Summary: {}/{} XOR cases passed.", pass_count, inputs.len());
}
