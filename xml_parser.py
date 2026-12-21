import gzip
from lxml import etree

def extract_author(author_elem):
    # Check for collective authorship
    collective_author = author_elem.findtext('.//CollectiveName')
    if collective_author:
        return collective_author.strip()

    last = author_elem.findtext('.//LastName')
    fore = author_elem.findtext('.//ForeName') or author_elem.findtext('.//Initials')
    if last and fore:
        return f"{last.strip()}, {fore.strip()}"
    elif last:
        return last.strip()
    else:
        return None

def extract_abstract_text(abstract_elem):
    # Check for label attribute
    label = abstract_elem.get('Label')
    # Bypass inner formatting tags like <b> and <i> with itertext()
    text = ''.join(abstract_elem.itertext()).strip()
    if label:
        # Add label to text for slightly more context for the embedding model
        return f"{label.strip()}: {text.strip()}"
    return text

def extract_year(article_elem):
    year = article_elem.findtext('.//PubDate/Year')
    if not year:
        # Handle cases where the year is not directly available
        medline_date = article_elem.findtext('.//PubDate/MedlineDate')
        if medline_date:
            # Extract the first four digits as the year
            year = medline_date[:4]
    return year

def parse_xml(file_path):
    with gzip.open(file_path, 'rb') as f:
        context = etree.iterparse(f, events=('end',), tag='PubmedArticle')
        for event, elem in context:
            # Extract relevant information from the XML element, may not exist in all articles
            article_data = {
                'pmid': elem.findtext('.//PMID'),
                'title': elem.findtext('.//ArticleTitle'),
                'abstract': [extract_abstract_text(abstract_node) for abstract_node in elem.findall('.//Abstract/AbstractText')],
                'authors': [extract_author(author) for author in elem.findall('.//Author')],
                'journal': elem.findtext('.//Journal/Title'),
                'pub_date': extract_year(elem)
            }
            yield article_data
            # Clear the element to free memory
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]

if __name__ == "__main__":
    stream = parse_xml('./pubmed_data/pubmed26n1100.xml.gz')

    for article in stream:
        print(article)
        # Wait for user input to continue to the next article
        input("Press Enter to continue...")