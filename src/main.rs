use avilex::prelude::*;
use avilex_relay::RelayPlugin;

fn main() {
    App::new().add_plugins(RelayPlugin).run();
}
