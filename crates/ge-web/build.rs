//! Keep the existing templates and static assets as the single source of truth.
//! Embedding assets also makes the distroless runtime independent of its cwd.
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn files(base: &Path, dir: &Path, out: &mut Vec<String>) {
    for file in fs::read_dir(dir).expect("web assets") {
        let path = file.expect("asset").path();
        if path.is_dir() {
            files(base, &path, out);
        } else if path.is_file() {
            out.push(
                path.strip_prefix(base)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace('\\', "/"),
            );
        }
    }
}

fn main() {
    let mut assets = String::new();
    for (name, kind, mac) in [
        ("templates", "&str", "include_str"),
        ("static", "&[u8]", "include_bytes"),
    ] {
        let dir = PathBuf::from("../../src/ge_advisor/web").join(name);
        println!("cargo:rerun-if-changed={}", dir.display());
        let mut paths = Vec::new();
        files(&dir, &dir, &mut paths);
        paths.sort();
        assets.push_str(&format!(
            "const {}: &[(&str,{kind})]=&[\n",
            name.to_uppercase()
        ));
        for path in paths {
            let include = format!("/../../src/ge_advisor/web/{name}/{path}");
            assets.push_str(&format!(
                "({path:?},{mac}!(concat!(env!(\"CARGO_MANIFEST_DIR\"),{include:?}))),\n"
            ));
        }
        assets.push_str("];\n");
    }
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("assets.rs"),
        assets,
    )
    .unwrap();
}
