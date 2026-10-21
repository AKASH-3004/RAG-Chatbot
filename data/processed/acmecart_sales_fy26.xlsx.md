## Spreadsheet: acmecart_sales_fy26.xlsx — sheet "Orders FY26"

Notes: AcmeCart — Order register FY2026 (sample data) Amounts in INR. Generated for ingestion testing.

SQL table: `sheets.acmecart_sales_fy26_orders_fy26` (19 rows). Columns:

- `region` (text) — values: East, North, South, West

- `order_id` (text) — 19 distinct values

- `customer` (text) — 9 distinct values

- `product` (text) — values: 27in Monitor, 34in Ultrawide, Laptop Stand, Mechanical Keyboard, USB-C Hub, Webcam 4K, Wireless Mouse

- `category` (text) — values: Accessories, Displays, Peripherals

- `units` (bigint) — min 8, max 300

- `unit_price` (bigint) — min 499, max 42999

- `order_date` (timestamp) — 19 distinct values

- `status` (text) — values: cancelled, delivered, pending, returned

- `revenue` (bigint) — min 59880, max 569970

Sample rows:

| region   | order_id   | customer    | product             | category    |   units |   unit_price | order_date          | status    |   revenue |
|:---------|:-----------|:------------|:--------------------|:------------|--------:|-------------:|:--------------------|:----------|----------:|
| North    | ORD-1001   | Zeta Retail | Wireless Mouse      | Accessories |     120 |          499 | 2026-01-14 00:00:00 | delivered |     59880 |
| North    | ORD-1002   | Zeta Retail | Mechanical Keyboard | Accessories |      40 |         3499 | 2026-01-28 00:00:00 | delivered |    139960 |
| North    | ORD-1003   | Pine Stores | 27in Monitor        | Displays    |      15 |        18999 | 2026-02-03 00:00:00 | delivered |    284985 |

### Row 1
acmecart_sales_fy26.xlsx — Orders FY26: region: North; order id: ORD-1001; customer:  Zeta Retail ; product: Wireless Mouse; category: Accessories; units: 120; unit price: 499; order date: 2026-01-14 00:00:00; status: delivered; revenue: 59880

### Row 2
acmecart_sales_fy26.xlsx — Orders FY26: region: North; order id: ORD-1002; customer:  Zeta Retail ; product: Mechanical Keyboard; category: Accessories; units: 40; unit price: 3499; order date: 2026-01-28 00:00:00; status: delivered; revenue: 139960

### Row 3
acmecart_sales_fy26.xlsx — Orders FY26: region: North; order id: ORD-1003; customer:  Pine Stores ; product: 27in Monitor; category: Displays; units: 15; unit price: 18999; order date: 2026-02-03 00:00:00; status: delivered; revenue: 284985

### Row 4
acmecart_sales_fy26.xlsx — Orders FY26: region: North; order id: ORD-1004; customer:  Pine Stores ; product: USB-C Hub; category: Accessories; units: 200; unit price: 1299; order date: 2026-02-19 00:00:00; status: returned; revenue: 259800

### Row 5
acmecart_sales_fy26.xlsx — Orders FY26: region: North; order id: ORD-1005; customer:  Orbit Mart ; product: Laptop Stand; category: Accessories; units: 85; unit price: 899; order date: 2026-03-07 00:00:00; status: delivered; revenue: 76415

### Row 6
acmecart_sales_fy26.xlsx — Orders FY26: region: South; order id: ORD-2001; customer:  Vista Tech ; product: 27in Monitor; category: Displays; units: 30; unit price: 18999; order date: 2026-01-09 00:00:00; status: delivered; revenue: 569970

### Row 7
acmecart_sales_fy26.xlsx — Orders FY26: region: South; order id: ORD-2002; customer:  Vista Tech ; product: 34in Ultrawide; category: Displays; units: 12; unit price: 42999; order date: 2026-02-11 00:00:00; status: delivered; revenue: 515988

### Row 8
acmecart_sales_fy26.xlsx — Orders FY26: region: South; order id: ORD-2003; customer:  Nova Office ; product: Mechanical Keyboard; category: Accessories; units: 60; unit price: 3499; order date: 2026-02-25 00:00:00; status: delivered; revenue: 209940

### Row 9
acmecart_sales_fy26.xlsx — Orders FY26: region: South; order id: ORD-2004; customer:  Nova Office ; product: Webcam 4K; category: Peripherals; units: 45; unit price: 5499; order date: 2026-03-18 00:00:00; status: pending; revenue: 247455

### Row 10
acmecart_sales_fy26.xlsx — Orders FY26: region: South; order id: ORD-2005; customer:  Vista Tech ; product: Wireless Mouse; category: Accessories; units: 300; unit price: 499; order date: 2026-03-29 00:00:00; status: delivered; revenue: 149700

### Row 11
acmecart_sales_fy26.xlsx — Orders FY26: region: East; order id: ORD-3001; customer:  Delta Supplies ; product: Webcam 4K; category: Peripherals; units: 25; unit price: 5499; order date: 2026-01-22 00:00:00; status: delivered; revenue: 137475

### Row 12
acmecart_sales_fy26.xlsx — Orders FY26: region: East; order id: ORD-3002; customer:  Delta Supplies ; product: Laptop Stand; category: Accessories; units: 150; unit price: 899; order date: 2026-02-14 00:00:00; status: delivered; revenue: 134850

### Row 13
acmecart_sales_fy26.xlsx — Orders FY26: region: East; order id: ORD-3003; customer:  Harbor Goods ; product: 34in Ultrawide; category: Displays; units: 8; unit price: 42999; order date: 2026-03-02 00:00:00; status: cancelled; revenue: 343992

### Row 14
acmecart_sales_fy26.xlsx — Orders FY26: region: East; order id: ORD-3004; customer:  Harbor Goods ; product: USB-C Hub; category: Accessories; units: 110; unit price: 1299; order date: 2026-03-21 00:00:00; status: delivered; revenue: 142890

### Row 15
acmecart_sales_fy26.xlsx — Orders FY26: region: West; order id: ORD-4001; customer:  Summit Co ; product: Laptop Stand; category: Accessories; units: 95; unit price: 899; order date: 2026-01-30 00:00:00; status: delivered; revenue: 85405

### Row 16
acmecart_sales_fy26.xlsx — Orders FY26: region: West; order id: ORD-4002; customer:  Summit Co ; product: 27in Monitor; category: Displays; units: 22; unit price: 18999; order date: 2026-02-08 00:00:00; status: delivered; revenue: 417978

### Row 17
acmecart_sales_fy26.xlsx — Orders FY26: region: West; order id: ORD-4003; customer:  Lumen Works ; product: Wireless Mouse; category: Accessories; units: 180; unit price: 499; order date: 2026-02-27 00:00:00; status: returned; revenue: 89820

### Row 18
acmecart_sales_fy26.xlsx — Orders FY26: region: West; order id: ORD-4004; customer:  Lumen Works ; product: Mechanical Keyboard; category: Accessories; units: 70; unit price: 3499; order date: 2026-03-12 00:00:00; status: delivered; revenue: 244930

### Row 19
acmecart_sales_fy26.xlsx — Orders FY26: region: West; order id: ORD-4005; customer:  Summit Co ; product: Webcam 4K; category: Peripherals; units: 35; unit price: 5499; order date: 2026-03-25 00:00:00; status: pending; revenue: 192465

## Spreadsheet: acmecart_sales_fy26.xlsx — sheet "Product Catalog"

SQL table: `sheets.acmecart_sales_fy26_product_catalog` (7 rows). Columns:

- `product` (text) — values: 27in Monitor, 34in Ultrawide, Laptop Stand, Mechanical Keyboard, USB-C Hub, Webcam 4K, Wireless Mouse

- `category` (text) — values: Accessories, Displays, Peripherals

- `list_price` (bigint) — min 499, max 42999

- `cost` (bigint) — min 320, max 33500

- `sku` (text) — values: SKU-LS-04, SKU-MK-02, SKU-MN-27, SKU-MN-34, SKU-UH-03, SKU-WC-4K, SKU-WM-01

- `stock` (bigint) — min 28, max 1450

Sample rows:

| product             | category    |   list_price |   cost | sku       |   stock |
|:--------------------|:------------|-------------:|-------:|:----------|--------:|
| Wireless Mouse      | Accessories |          499 |    320 | SKU-WM-01 |    1450 |
| Mechanical Keyboard | Accessories |         3499 |   2100 | SKU-MK-02 |     380 |
| 27in Monitor        | Displays    |        18999 |  14200 | SKU-MN-27 |      95 |

### Row 1
acmecart_sales_fy26.xlsx — Product Catalog: product: Wireless Mouse; category: Accessories; list price: 499; cost: 320; sku: SKU-WM-01; stock: 1450

### Row 2
acmecart_sales_fy26.xlsx — Product Catalog: product: Mechanical Keyboard; category: Accessories; list price: 3499; cost: 2100; sku: SKU-MK-02; stock: 380

### Row 3
acmecart_sales_fy26.xlsx — Product Catalog: product: 27in Monitor; category: Displays; list price: 18999; cost: 14200; sku: SKU-MN-27; stock: 95

### Row 4
acmecart_sales_fy26.xlsx — Product Catalog: product: 34in Ultrawide; category: Displays; list price: 42999; cost: 33500; sku: SKU-MN-34; stock: 28

### Row 5
acmecart_sales_fy26.xlsx — Product Catalog: product: USB-C Hub; category: Accessories; list price: 1299; cost: 740; sku: SKU-UH-03; stock: 610

### Row 6
acmecart_sales_fy26.xlsx — Product Catalog: product: Laptop Stand; category: Accessories; list price: 899; cost: 410; sku: SKU-LS-04; stock: 820

### Row 7
acmecart_sales_fy26.xlsx — Product Catalog: product: Webcam 4K; category: Peripherals; list price: 5499; cost: 3850; sku: SKU-WC-4K; stock: 160

## Spreadsheet: acmecart_sales_fy26.xlsx — sheet "Notes"

Notes: Data quality notes for the FY26 order register Revenue is Units × Unit Price and excludes GST. Returned and cancelled orders are kept in the register but must be excluded from revenue reporting. The North region was onboarded in January 2026, so it has no data before that. Contact: analytics@acmecart.example for corrections.