SELECT publisher, count(*) AS broj_knjiga 
FROM psz_books.book_cleaned
GROUP BY publisher
ORDER BY count(*) DESC
LIMIT 10;