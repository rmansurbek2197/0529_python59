from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk import download
download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

class SentimentAnalyzer:
    def __init__(self, text):
        self.text = text

    def analyze(self):
        sentiment = sia.polarity_scores(self.text)
        if sentiment['compound'] >= 0.05:
            return 'Positive'
        elif sentiment['compound'] <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    def get_scores(self):
        return sia.polarity_scores(self.text)

def main():
    texts = ['I love this product', 'I hate this product', 'This product is okay']
    for text in texts:
        analyzer = SentimentAnalyzer(text)
        print(f'Text: {text}, Sentiment: {analyzer.analyze()}')
        print(f'Text: {text}, Scores: {analyzer.get_scores()}')
        print('------------------------')

if __name__ == '__main__':
    main()

class AdvancedSentimentAnalyzer:
    def __init__(self, text):
        self.text = text

    def analyze(self):
        sentiment = sia.polarity_scores(self.text)
        if sentiment['compound'] >= 0.05:
            return {'sentiment': 'Positive', 'score': sentiment['compound']}
        elif sentiment['compound'] <= -0.05:
            return {'sentiment': 'Negative', 'score': sentiment['compound']}
        else:
            return {'sentiment': 'Neutral', 'score': sentiment['compound']}

    def get_scores(self):
        return sia.polarity_scores(self.text)

def advanced_main():
    texts = ['I love this product', 'I hate this product', 'This product is okay']
    for text in texts:
        analyzer = AdvancedSentimentAnalyzer(text)
        print(f'Text: {text}, Sentiment: {analyzer.analyze()}')
        print(f'Text: {text}, Scores: {analyzer.get_scores()}')
        print('------------------------')

if __name__ == '__main__':
    main()
    advanced_main()