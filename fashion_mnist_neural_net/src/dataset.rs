use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;
use flate2::read::GzDecoder;

pub struct Dataset {
    pub images: Vec<Vec<f32>>,
    pub labels: Vec<u8>,
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut buffer = [0u8; 4];
    reader.read_exact(&mut buffer)?;
    Ok(u32::from_be_bytes(buffer))
}

pub fn load_dataset(images_path: &str, labels_path: &str) -> io::Result<Dataset> {
    // Read labels
    let mut labels_file = File::open(labels_path)?;
    let magic_label = read_u32(&mut labels_file)?;
    if magic_label != 2049 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid labels magic number"));
    }
    let num_labels = read_u32(&mut labels_file)? as usize;
    let mut labels = vec![0u8; num_labels];
    labels_file.read_exact(&mut labels)?;

    // Read images
    let mut images_file = File::open(images_path)?;
    let magic_image = read_u32(&mut images_file)?;
    if magic_image != 2051 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid images magic number"));
    }
    let num_images = read_u32(&mut images_file)? as usize;
    let num_rows = read_u32(&mut images_file)? as usize;
    let num_cols = read_u32(&mut images_file)? as usize;

    if num_images != num_labels {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Mismatch between image and label counts"));
    }

    let image_size = num_rows * num_cols;
    let mut images = Vec::with_capacity(num_images);

    let mut buffer = vec![0u8; image_size];
    for _ in 0..num_images {
        images_file.read_exact(&mut buffer)?;
        // Normalize to 0.0 - 1.0
        let img_f32: Vec<f32> = buffer.iter().map(|&p| p as f32 / 255.0).collect();
        images.push(img_f32);
    }

    Ok(Dataset { images, labels })
}

pub fn download_file(url: &str, output_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    if Path::new(output_path).exists() {
        return Ok(());
    }

    if let Some(parent) = Path::new(output_path).parent() {
        fs::create_dir_all(parent)?;
    }

    println!("Downloading {}...", url);
    let response = reqwest::blocking::get(url)?;
    
    println!("Extracting to {}...", output_path);
    let mut decoder = GzDecoder::new(response);
    let mut out_file = File::create(output_path)?;
    io::copy(&mut decoder, &mut out_file)?;
    
    Ok(())
}

pub fn download_fashion_mnist(base_dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    let files = [
        ("train-images-idx3-ubyte", "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz"),
        ("train-labels-idx1-ubyte", "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz"),
        ("t10k-images-idx3-ubyte", "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz"),
        ("t10k-labels-idx1-ubyte", "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz"),
    ];

    for (filename, url) in files.iter() {
        let output_path = format!("{}/{}", base_dir, filename);
        download_file(url, &output_path)?;
    }

    Ok(())
}
