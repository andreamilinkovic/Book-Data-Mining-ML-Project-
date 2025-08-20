SET SQL_SAFE_UPDATES = 0;
DELETE FROM book_cleaned;
SET SQL_SAFE_UPDATES = 1;

ALTER TABLE book_cleaned AUTO_INCREMENT = 1;

LOAD DATA INFILE 'C:\\Users\\Public\\Downloads\\vulkan_cleaned.csv'
INTO TABLE book_cleaned
FIELDS TERMINATED BY ','
ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 ROWS (title,@authors,@categories,@publisher,@year,@pages,@cover,@format,@description,@price)
SET authors = NULLIF(@authors, ''), categories = NULLIF(@categories, ''), publisher = NULLIF(@publisher, ''), 
year = NULLIF(@year, ''), pages = NULLIF(@pages, ''), cover = NULLIF(@cover, ''), format = NULLIF(@format, ''), 
description = NULLIF(@description, ''), price = NULLIF(@price, '')
;