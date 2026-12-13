// Synthetic price history and a GE snapshot shared by ledger and HTTP tests.
const T: i64 = 1_794_916_800;
const NOW: i64 = T + 13;
const WHIP: i64 = 4151;
const BOND: i64 = 13190;

fn market() -> Result<(tempfile::TempDir, Config, Connection)> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Default::default()
    };
    db::initialize_storage(&cfg)?;
    let writer = db::market_connection(&cfg, false)?;
    writer.execute_batch(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
         VALUES (4151,'Abyssal whip',1,70,1794906000),(13190,'Old school bond',0,100,1794906000);
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<24)
         INSERT INTO fetch_log SELECT '5m',1794916800-i*300,1794916820-i*300,200,1500,0 FROM n;
         INSERT INTO bucket_5m SELECT ts,4151,1100.0,400,1000.0,400 FROM fetch_log WHERE endpoint='5m';
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<168)
         INSERT INTO fetch_log SELECT '1h',1794916800-i*3600,1794916840-i*3600,200,3000,0 FROM n;
         INSERT INTO bucket_1h SELECT ts,4151,1100.0,4800,1000.0,4800 FROM fetch_log WHERE endpoint='1h';
         INSERT INTO latest VALUES (4151,1100,1794916770,1000,1794916780,1794916800);"
    )?;
    let conn = db::account_connection(&cfg)?;
    Ok((dir, cfg, conn))
}

fn save_board(conn: &Connection, cfg: &Config, occupied: i64, cash: i64) -> Result<()> {
    let slots: Vec<_> = (0..8).map(|i| {
        if i >= occupied {
            json!({"slot":i,"seen":true,"state":"EMPTY","item_id":0,"price":0,"qty":0,"filled":0,"spent":0})
        } else {
            let (price, qty) = if i == 7 { (7, 5720) } else { (10, 10000) };
            json!({"slot":i,"seen":true,"state":"BUYING","item_id":BOND,"price":price,
                "qty":qty,"filled":0,"spent":0,"collected_qty":0,"collected_gp":0})
        }
    }).collect();
    let board = json!({"saved_at":NOW-30,"logged_in":true,"bank_seen":NOW-30,"bank_loaded":true,
        "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":cash,"slots":slots});
    ge_bridge::save(conn, &board, NOW - 30, Some(cfg))?;
    Ok(())
}
