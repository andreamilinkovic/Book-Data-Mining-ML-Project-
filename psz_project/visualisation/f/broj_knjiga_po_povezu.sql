SELECT cover, count(*) AS broj_knjiga 
FROM psz_books.book_cleaned
WHERE year <= CURDATE() and year > YEAR(CURDATE()) - 3
GROUP BY cover
ORDER BY count(*) DESC;