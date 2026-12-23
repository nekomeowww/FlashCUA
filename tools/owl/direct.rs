use auv_driver_common::{CaptureOptions, Click, ClickModifiers, Driver, Point};
use auv_driver_linux_x11::X11Driver;
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected private frame path")?;
    let session = if std::env::var_os("BENCH_FAST").is_some() {
        X11Driver.open_local_without_button_delay()?
    } else {
        X11Driver.open_local()?
    };
    println!("READY");
    for line in io::stdin().lines() {
        let line = line?;
        match line.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["rgba"] => {
                let frame = session.display().capture(CaptureOptions::default())?;
                std::fs::write(&path, frame.capture.image.into_raw())?;
            }
            ["click", x, y] => {
                session.input().click_at(
                    Point::new(x.parse()?, y.parse()?),
                    Click::Single,
                    ClickModifiers::default(),
                )?;
            }
            _ => return Err("unknown command".into()),
        }
        println!("OK done");
        io::stdout().flush()?;
    }
    Ok(())
}
