# Data

The [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015, CC BY 4.0) contains all transactions of a UK-based online gift retailer from 1 Dec 2010 to 9 Dec 2011. It has 541,909 lines with these columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID and Country.

It is not committed here. `python scripts/run_segmentation.py` downloads it into this folder on first run. You can also call `segmentation.data.download(Path("data"))` directly.
