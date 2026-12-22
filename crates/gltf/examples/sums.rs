//! Prints what is in some models: `sums <file.glb>...`. The sums tell two readers apart.

fn main() {
    for path in std::env::args().skip(1) {
        let start = std::time::Instant::now();
        let glb = std::fs::read(&path).expect("a file");
        let parts = match three_gltf::Gltf::read(&glb) {
            Ok(gltf) => gltf.parts(),
            Err(error) => {
                println!("{path}: {error}");
                continue;
            }
        };
        eprintln!("{path}: {:.1} ms", start.elapsed().as_secs_f64() * 1000.0);
        for part in parts {
            let mut line = format!("{path} {}", part.name);
            for (name, own) in part.geometry.attributes() {
                let three_core::AttributeData::F32(data) = &own.data else { unreachable!() };
                let sum: f64 = data.iter().enumerate().map(|(i, v)| f64::from(*v) * (i % 97 + 1) as f64).sum();
                line += &format!(" {name}:{}x{}={:.3}", own.count(), own.size, sum);
            }
            let index = part.geometry.index().map_or(&[][..], |index| index);
            let sum: u64 = index.iter().enumerate().map(|(i, v)| u64::from(*v) * (i as u64 % 97 + 1)).sum();
            println!("{line} index:{}={sum}", index.len());
        }
    }
}
