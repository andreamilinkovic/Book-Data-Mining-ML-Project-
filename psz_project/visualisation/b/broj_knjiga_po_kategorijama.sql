SELECT categories, count(*) AS broj_knjiga 
FROM psz_books.book_cleaned
GROUP BY categories
ORDER BY count(*) DESC;