use collision_lab::World;

fn main() {
    let world = World::default();
    println!(
        "Collision Lab | headless | agentes: {}",
        world.agents().len()
    );
}
