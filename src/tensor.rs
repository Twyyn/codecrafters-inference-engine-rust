use std::{collections::HashMap, fs, path::Path, process};

#[allow(dead_code)]
pub struct Tensor<const N: usize> {
    dtype: Dtype,
    shape: [usize; N],
    values: Values,
}

impl<const N: usize> Tensor<N> {
    pub fn new(dtype: Dtype, shape: [usize; N], values: Values) -> Self {
        Self {
            dtype,
            shape,
            values,
        }
    }
}

pub enum Values {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

pub enum Dtype {
    F32,
    I32,
}

impl TryFrom<&str> for Dtype {
    type Error = String;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        match value {
            "F32" => Ok(Dtype::F32),
            "I32" => Ok(Dtype::I32),
            _ => Err(format!("Unsupported dtype: {value}")),
        }
    }
}

/// Reads every tensor in a safetensors file, with all of its numbers.
#[allow(dead_code)]
fn load_tensors(path: impl AsRef<Path>) -> HashMap<String, Tensor<2>> {
    let file = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&file[8..8 + header_len]).unwrap();
    let data = &file[8 + header_len..];

    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().unwrap().to_string();
        let shape: Vec<u64> = info["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|dim| dim.as_u64().unwrap())
            .collect();
        let offsets = info["data_offsets"].as_array().unwrap();
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        let values: Vec<f32> = data[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                let bits = u32::from_le_bytes(*chunk);
                match dtype.as_str() {
                    "F32" => f32::from_bits(bits),
                    "I32" => bits as i32 as f32,
                    _ => {
                        eprintln!("unsupported dtype {dtype}");
                        process::exit(1);
                    }
                }
            })
            .collect();
        tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                values,
            },
        );
    }
    tensors
}
