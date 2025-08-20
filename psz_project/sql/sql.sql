SELECT categories, count(*) AS count FROM psz_books.book_cleaned GROUP BY categories;

SELECT publisher, count(*) AS count FROM psz_books.book_cleaned GROUP BY publisher;

SELECT count(*) AS broj_knjiga_ljubav FROM psz_books.book_cleaned WHERE description LIKE '%ljubav%';

SELECT year, count(*) AS count FROM psz_books.book_cleaned
WHERE year <= CURDATE() and year >= YEAR(CURDATE()) - 7
GROUP BY year ORDER BY year DESC;

SELECT title,authors,categories,publisher,year,pages,cover,format,description,price FROM psz_books.book_cleaned
ORDER BY price DESC
LIMIT 30;

SELECT title,authors,categories,publisher,year,pages,cover,format,description,price FROM psz_books.book_cleaned
WHERE year = 2023 or year = 2024
ORDER BY price ASC;

SELECT title, pages FROM psz_books.book_cleaned
ORDER BY pages DESC
LIMIT 30;

SELECT title, price FROM psz_books.book_cleaned
ORDER BY price DESC
LIMIT 30;

SELECT title, format FROM psz_books.book_cleaned
ORDER BY format DESC
LIMIT 30;
