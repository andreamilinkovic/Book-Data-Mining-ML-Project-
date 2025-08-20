import scrapy
import re


class BookSpider(scrapy.Spider):
    name = 'vulkan_crawler'
    allowed_domains = ['knjizare-vulkan.rs']
    start_urls = ['https://www.knjizare-vulkan.rs/domace-knjige/']

    def parse(self, response):
        # Parse products on the initial page
        self.parse_books(response)

        # Simulate AJAX requests for subsequent pages
        for page_number in range(2, 1031):
            ajax_url = f'https://www.knjizare-vulkan.rs/domace-knjige/page-{page_number}'
            yield scrapy.Request(
                url=ajax_url,
                callback=self.parse_books
            )

    def parse_books(self, response):
        print('*** PARSE_BOOKS ***')
        # Extract book URLs and follow them
        book_links = response.css('a.product-link::attr(href)').getall()[::2]
        for link in book_links:
            yield scrapy.Request(url=link, callback=self.parse_book, priority=1)

    def parse_book(self, response):
        print('*** BOOK ***', response.css('div.title h1 span::text').get().strip())

        # title
        title_ = response.css('div.title h1 span::text').get().strip()

        # authors
        authors_ = ''.join(response.css('div.product-tab-specification table.table tr td:contains("Autor")')
                           .xpath('..').css('td a::text').getall())
        if authors_ is not None and authors_ != []:
            authors_ = authors_.strip()


        # categories
        categories_ = ''.join(response.css('div.product-tab-specification table.table tr td:contains("Kategorija")')
                              .xpath('..').css('td a::text').getall())
        if categories_ is not None and categories_ != []:
            categories_ = categories_.strip()

        # publisher
        publisher_ = ''.join(response.css('div.product-tab-specification table.table tr td:contains("Izdavač")')
                             .xpath('..').css('td a::text').getall())
        if publisher_ is not None and publisher_ != []:
            publisher_ = publisher_.strip()

        # format
        format_ = (response.css('div.product-tab-specification table.table tr td:contains("Format")')
                    .xpath('..').css('td::text').getall())
        if format_ is not None and format_ != []:
            format_ = format_[1].strip()

        # pages
        pages_ = (response.css('div.product-tab-specification table.table tr td:contains("Strana")')
                    .xpath('..').css('td::text').getall())
        if pages_ is not None and pages_ != []:
            pages_ = int(pages_[1])

        # cover
        cover_ = (response.css('div.product-tab-specification table.table tr td:contains("Povez")')
                    .xpath('..').css('td::text').getall())
        if cover_ is not None and cover_ != []:
            cover_ = cover_[1].strip()

        # year
        year_ = (response.css('div.product-tab-specification table.table tr td:contains("Godina")')
                    .xpath('..').css('td::text').getall())
        if year_ is not None and year_ != []:
            year_ = int(year_[1])

        # description
        description_ = ''.join(response.css('div#tab_product_description::text').getall())
        if description_ is not None and description_ != []:
            description_ = description_.strip()
            description_ = description_.replace('\n', '').replace('\r', '.')

        # price
        price_ = ''.join(response.css('span.product-price-value::text').getall())
        if price_ is not None and price_ != []:
            price_ = price_.strip()
            price_ = price_.replace('.', '').replace(',', '.')
            price_ = float(price_)

        yield {
            "title": title_,
            "authors": authors_,
            "categories": categories_,
            "publisher": publisher_,
            "year": year_,
            "pages": pages_,
            "cover": cover_,
            "format": format_,
            "description": description_,
            "price": price_
        }
