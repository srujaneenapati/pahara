"""Name and place inventories for synthetic data. Covers the major naming
traditions in India so the model does not learn one region's names only."""

# Northeast and Himalayan names (often a single given name)
NORTHEAST = ["Lalremruata", "Lalthanzuala", "Zothanpuii", "Tenzin", "Pema", "Dorjee", "Karma", "Ngawang", "Bijoy",
             "Thoiba", "Linthoi", "Chingkhei", "Imtiwapang", "Temsula", "Kekhrie", "Nuni", "Bhaichung", "Sonam"]

FIRST = {
    "north": {
        "m": ["Rahul", "Amit", "Rohit", "Vikas", "Sanjay", "Ankit", "Deepak", "Manish", "Rakesh", "Arjun", "Vivek", "Saurabh",
              "Gaurav", "Nitin", "Pankaj", "Ajay", "Varun", "Harsh", "Kunal", "Yash", "Aditya", "Abhishek", "Mohit", "Sachin"],
        "f": ["Priya", "Neha", "Pooja", "Anjali", "Sunita", "Kavita", "Ritu", "Shweta", "Pallavi", "Nisha", "Sakshi", "Megha",
              "Aarti", "Komal", "Swati", "Divya", "Jyoti", "Rekha", "Seema", "Tanvi", "Isha", "Khushi", "Simran", "Payal"],
    },
    "telugu": {
        "m": ["Srinivas", "Venkatesh", "Ramesh", "Suresh", "Naveen", "Praveen", "Kiran", "Ravi", "Mahesh", "Harish", "Sai",
              "Chaitanya", "Vamsi", "Pavan", "Srikanth", "Nagaraju", "Satyanarayana", "Raghu", "Anil", "Srujan", "Teja", "Karthik"],
        "f": ["Lakshmi", "Padma", "Sravani", "Swathi", "Bhavani", "Sirisha", "Haritha", "Keerthi", "Madhavi", "Sujatha",
              "Anusha", "Divya", "Sowmya", "Ramya", "Mounika", "Navya", "Pranathi", "Spandana", "Tejaswini", "Vaishnavi"],
    },
    "tamil": {
        "m": ["Karthikeyan", "Murugan", "Senthil", "Arun", "Balaji", "Ganesh", "Vignesh", "Saravanan", "Prakash", "Dinesh",
              "Rajkumar", "Selvam", "Manikandan", "Aravind", "Gokul", "Hari", "Kumaran", "Sathish"],
        "f": ["Meena", "Kavya", "Revathi", "Priyanka", "Deepa", "Gayathri", "Nandhini", "Sangeetha", "Malathi", "Vidhya",
              "Abirami", "Bharathi", "Janani", "Kalaivani", "Thenmozhi", "Yamuna"],
    },
    "kannada_malayalam": {
        "m": ["Manjunath", "Prajwal", "Darshan", "Yogesh", "Shivakumar", "Basavaraj", "Anoop", "Sreejith", "Vishnu", "Jithin",
              "Arjun", "Nikhil", "Akhil", "Rahul", "Sujith", "Bijoy"],
        "f": ["Shilpa", "Rashmi", "Pavithra", "Bhoomika", "Sahana", "Aishwarya", "Anju", "Reshma", "Athira", "Lekshmi",
              "Sreelakshmi", "Neethu", "Divya", "Aparna", "Gopika", "Arya"],
    },
    "east_west": {
        "m": ["Sourav", "Arnab", "Subhajit", "Debashish", "Rohan", "Siddharth", "Tushar", "Omkar", "Chirag", "Hardik",
              "Jignesh", "Parth", "Bhavesh", "Kaustav", "Abhijit", "Pratik", "Swapnil", "Mihir"],
        "f": ["Ananya", "Riya", "Moumita", "Sneha", "Ishita", "Shreya", "Rutuja", "Snehal", "Hetal", "Krupa", "Dhwani",
              "Bijal", "Mitali", "Paromita", "Aishani", "Sayali"],
    },
    "punjabi": {
        "m": ["Gurpreet", "Harpreet", "Manpreet", "Jaspreet", "Harjit", "Amarjeet", "Kuldeep", "Balwinder", "Jaswinder", "Navdeep"],
        "f": ["Simranjeet", "Harleen", "Gurleen", "Jasleen", "Navneet", "Rajwinder", "Amandeep", "Kiranjeet"],
    },
    "muslim": {
        "m": ["Mohammed", "Imran", "Faisal", "Arif", "Salman", "Zaid", "Irfan", "Sameer", "Asif", "Rizwan", "Tariq", "Nadeem",
              "Abdul", "Shahid", "Aamir", "Junaid"],
        "f": ["Ayesha", "Fatima", "Sana", "Zoya", "Nazia", "Rukhsar", "Heena", "Shabana", "Farah", "Mehwish", "Asma", "Rubina"],
    },
    "christian": {
        "m": ["Joseph", "Thomas", "George", "Francis", "Anthony", "Sebastian", "Jacob", "Paul", "Xavier", "Abraham"],
        "f": ["Mary", "Teresa", "Grace", "Jessy", "Sheeba", "Annie", "Riya", "Merlin", "Elizabeth", "Sophia"],
    },
}

LAST = {
    "north": ["Sharma", "Verma", "Gupta", "Singh", "Kumar", "Yadav", "Mishra", "Pandey", "Tiwari", "Chauhan", "Agarwal",
              "Srivastava", "Saxena", "Jain", "Bansal", "Malhotra", "Kapoor", "Chopra", "Rastogi", "Dubey"],
    "telugu": ["Reddy", "Rao", "Naidu", "Chowdary", "Varma", "Raju", "Goud", "Yadav", "Sastry", "Murthy", "Babu",
               "Eenapati", "Kondapalli", "Gajula", "Bandi", "Peddi", "Vemula", "Nallapati", "Kotha", "Bommireddy"],
    "tamil": ["Iyer", "Iyengar", "Pillai", "Mudaliar", "Chettiar", "Natarajan", "Subramanian", "Krishnan", "Raman",
              "Venkataraman", "Sundaram", "Shanmugam", "Rajendran", "Ramasamy"],
    "kannada_malayalam": ["Gowda", "Hegde", "Shetty", "Rai", "Bhat", "Kamath", "Nair", "Menon", "Pillai", "Kurup", "Nambiar",
                          "Panicker", "Warrier", "Kutty"],
    "east_west": ["Banerjee", "Chatterjee", "Mukherjee", "Das", "Ghosh", "Bose", "Sen", "Roy", "Patil", "Deshmukh", "Kulkarni",
                  "Joshi", "Patel", "Shah", "Mehta", "Desai", "Jadhav", "Pawar", "Bhatt", "Trivedi"],
    "punjabi": ["Singh", "Kaur", "Gill", "Sandhu", "Sidhu", "Dhillon", "Grewal", "Bajwa", "Brar", "Randhawa"],
    "muslim": ["Khan", "Shaikh", "Ansari", "Siddiqui", "Qureshi", "Syed", "Hussain", "Pathan", "Mirza", "Rizvi", "Baig", "Ali"],
    "christian": ["D'Souza", "Fernandes", "Pereira", "Rodrigues", "Thomas", "Mathew", "Varghese", "Joseph", "Kurian", "Pinto"],
}

# Prefixes that are part of the name itself (abbreviated first names)
NAME_PREFIXES = ["Sk.", "Md.", "Mohd.", "Syed", "Kum."]

# Places, buildings and events named after people: NOT personal data.
NAMED_THINGS = ["{n} Stadium", "{n} Hospital", "{n} Memorial School", "{n} Marg", "{n} Nagar Metro Station",
                "{n} Engineering College", "{n} Auditorium", "{n} Chowk", "{n} Bhavan", "{n} Park"]
FESTIVALS = ["Lakshmi Puja", "Gandhi Jayanti", "Ganesh Chaturthi", "Krishna Janmashtami", "Ram Navami", "Durga Puja",
             "Guru Nanak Jayanti", "Ambedkar Jayanti", "Shiv Mandir", "Hanuman Temple", "Saraswati Vidya Mandir",
             "Sai Baba Temple", "Ayyappa Swamy temple", "Venkateswara Temple"]
FAMOUS = ["Rahul Dravid", "Sachin Tendulkar", "Indira Gandhi", "Rajiv Gandhi", "Sardar Patel", "Netaji Subhash",
          "Kalpana Chawla", "APJ Abdul Kalam", "Bhagat Singh", "Sarojini Naidu", "Jawaharlal Nehru", "Mother Teresa"]

TITLES = ["Mr.", "Mrs.", "Ms.", "Dr.", "Shri", "Smt.", "Sri", "Kumari", "Mr", "Mrs", "Dr"]

# Address parts, grouped by city so localities and PIN prefixes stay consistent.
CITIES = [
    ("Hyderabad", "Telangana", "500", ["Banjara Hills", "Jubilee Hills", "Madhapur", "Gachibowli", "Kukatpally", "Ameerpet",
                                       "Begumpet", "Kondapur", "Dilsukhnagar", "Secunderabad", "Miyapur", "Uppal"]),
    ("Bengaluru", "Karnataka", "560", ["Koramangala", "Indiranagar", "Whitefield", "HSR Layout", "Jayanagar", "BTM Layout",
                                       "Malleshwaram", "Electronic City", "Marathahalli", "Hebbal", "Yelahanka"]),
    ("Chennai", "Tamil Nadu", "600", ["T. Nagar", "Adyar", "Anna Nagar", "Velachery", "Mylapore", "Tambaram", "Porur",
                                      "Nungambakkam", "Besant Nagar", "Guindy"]),
    ("Mumbai", "Maharashtra", "400", ["Andheri West", "Bandra East", "Powai", "Dadar", "Borivali", "Goregaon East", "Chembur",
                                      "Malad West", "Thane West", "Vashi"]),
    ("Pune", "Maharashtra", "411", ["Kothrud", "Hinjewadi", "Baner", "Viman Nagar", "Hadapsar", "Wakad", "Aundh"]),
    ("New Delhi", "Delhi", "110", ["Lajpat Nagar", "Karol Bagh", "Dwarka Sector 12", "Rohini Sector 7", "Saket", "Janakpuri",
                                   "Mayur Vihar Phase 1", "Vasant Kunj"]),
    ("Kolkata", "West Bengal", "700", ["Salt Lake Sector V", "Park Street", "Ballygunge", "New Town", "Behala", "Dum Dum"]),
    ("Ahmedabad", "Gujarat", "380", ["Navrangpura", "Satellite", "Bopal", "Maninagar", "Vastrapur", "Chandkheda"]),
    ("Vijayawada", "Andhra Pradesh", "520", ["Benz Circle", "Governorpet", "Patamata", "Labbipet", "Moghalrajpuram"]),
    ("Visakhapatnam", "Andhra Pradesh", "530", ["MVP Colony", "Dwaraka Nagar", "Gajuwaka", "Seethammadhara", "Madhurawada"]),
    ("Kochi", "Kerala", "682", ["Kakkanad", "Edappally", "Vyttila", "Kaloor", "Palarivattom", "Fort Kochi"]),
    ("Jaipur", "Rajasthan", "302", ["Malviya Nagar", "Vaishali Nagar", "Mansarovar", "C-Scheme", "Raja Park"]),
    ("Lucknow", "Uttar Pradesh", "226", ["Gomti Nagar", "Hazratganj", "Aliganj", "Indira Nagar", "Alambagh"]),
    ("Warangal", "Telangana", "506", ["Hanamkonda", "Kazipet", "Subedari", "Nakkalagutta"]),
    ("Coimbatore", "Tamil Nadu", "641", ["RS Puram", "Gandhipuram", "Peelamedu", "Saibaba Colony"]),
]

BUILDINGS = ["Sai Residency", "Green Valley Apartments", "Lakshmi Nilayam", "Sri Krishna Towers", "Prestige Lakeside",
             "Lodha Splendora", "Brigade Gardenia", "My Home Avatar", "Aparna Sarovar", "Rajapushpa Atria", "Shanti Kunj",
             "Mahalakshmi Enclave", "Royal Palms", "Sunshine Heights", "Vasant Vihar Society", "Om Sai Apartments",
             "Kamdhenu CHS", "Ganga Jamuna Complex", "Srinivasa Nilayam", "Annapurna Residency"]

STREETS = ["Road No. 12", "Road No. 36", "MG Road", "Main Road", "4th Cross", "2nd Main", "100 Feet Road", "Station Road",
           "Gandhi Road", "Nehru Street", "Temple Street", "SV Road", "LBS Marg", "Link Road", "Ring Road", "1st Avenue",
           "Church Street", "Market Road", "8th Cross, 3rd Block", "Lane 5"]

UNITS_EXTRA = ["Room {n}, Boys Hostel {k}", "Shop No. {n}", "c/o {shop}", "Ward No. {k}", "Quarter No. {n}",
               "Gali No. {k}", "Block {L}, Sector {k}", "Survey No. {n}"]
SHOPS = ["Ramesh Traders", "Sri Balaji Stores", "Gupta General Store", "Lakshmi Textiles", "New India Medicals"]
VILLAGES = [("Kondapalli", "Ibrahimpatnam", "NTR District", "Andhra Pradesh"), ("Rampur", "Barabanki", "Barabanki",
            "Uttar Pradesh"), ("Chinnapalem", "Narasaraopet", "Palnadu", "Andhra Pradesh"), ("Hasanpur", "Rewari",
            "Rewari", "Haryana"), ("Kallur", "Raichur", "Raichur", "Karnataka"), ("Pochampally", "Bhongir",
            "Yadadri Bhuvanagiri", "Telangana")]

LANDMARKS = ["Near Apollo Hospital", "Opp. SBI Bank", "Behind Ratnadeep Supermarket", "Near Bus Stand", "Opp. Metro Station",
             "Near Hanuman Temple", "Beside Reliance Fresh", "Near Government School", "Opposite Big Bazaar"]

# Hard negatives: look like names or places but are not personal data.
ORGS = ["HDFC Bank", "ICICI Bank", "State Bank of India", "Infosys", "Tata Motors", "Reliance Jio", "Apollo Hospitals",
        "Dr. Reddy's Laboratories", "Bajaj Finance", "Mahindra Finance", "Swiggy", "Zomato", "Flipkart", "Paytm",
        "Kotak Mahindra Bank", "Axis Bank", "Wipro", "Murugappa Group", "Sundaram Finance", "Birla Sun Life",
        "Godrej Properties", "Shriram Finance", "Muthoot Finance", "Ramky Infra", "Raymond", "Lakshmi Machine Works"]
GENERIC_PLACES = ["Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Pune", "Delhi", "Kolkata", "Telangana", "Kerala",
                  "Gujarat", "Andhra Pradesh", "Tamil Nadu", "Vizag", "Kochi", "Jaipur", "Lucknow", "Noida", "Gurgaon"]
PLACE_PHRASES = ["the Hyderabad office", "our Pune branch", "Mumbai airport", "the Chennai warehouse", "the Bengaluru region",
                 "south India", "the Gachibowli campus", "the Andheri store", "our Koramangala office", "the Jubilee Hills branch"]


# Names that are also ordinary words, with phrases using the word NOT as a name.
WORDY_NAMES = {
    "Joy": ["no joy yet", "joy to all"], "Hope": ["hope it reaches", "I hope so"], "Sunny": ["sunny weather", "a sunny day"],
    "Happy": ["not happy with it", "happy to help"], "Baby": ["baby is sleeping", "baby food"], "Prince": ["prince of the city"],
    "April": ["april EMI", "in April"], "May": ["may be late", "in May"], "Rose": ["rose plant", "price rose"],
    "Lily": ["lily flowers"], "Angel": ["angel investor"], "Daisy": ["daisy print"], "Asha": ["koi asha nahi", "asha hai"],
    "Kiran": ["pehli kiran", "suraj ki kiran"], "Anbu": ["anbu irundha podhum"], "Chandana": ["chandana soap"],
    "Mishti": ["mishti doi"], "Raja": ["raja jaisa", "act like raja"], "Lal": ["lal colour", "lal mirch"],
    "Pinky": ["pinky finger"], "Lucky": ["lucky draw", "you are lucky"], "Honey": ["honey bottle"], "Sweety": ["sweety pie"],
    "Bunty": ["bunty bubly"], "Golu": ["golu doll"], "Munna": ["munna bhai"], "Dolly": ["dolly shot"], "Rocky": ["rocky road"],
    "Bharat": ["Bharat Petroleum", "Bharat bandh"], "Allen": ["Allen Solly"], "Apollo": ["Apollo pharmacy"],
    "Ganga": ["ganga jal"], "Shanti": ["shanti se", "shanti nagar"], "Sagar": ["sagar ratna"], "Deepak": ["deepak jalao"],
}

# Field labels and abbreviations in Indian forms: never names or addresses.
FORM_LABELS_PERSON = ["NAME", "Name", "APPLICANT", "Applicant", "CUST NM", "CUSTOMER NAME", "PROPOSER", "INSURED",
                      "BORROWER", "Account Holder", "SURNAME", "GIVEN NAME", "Patient", "PT NAME", "Employee"]
FORM_LABELS_REL = ["S/O", "W/O", "D/O", "C/O", "Father's name", "FATHER NAME", "Husband name", "HUSBAND NAME",
                   "Guardian", "Spouse", "Mother's name"]
FORM_LABELS_ADDR = ["ADDRESS", "Address", "ADDR", "R/O", "Permanent address", "Present address", "Correspondence address",
                    "Residential Address", "Addr"]
FORM_FILLERS = ["Nominee: SELF", "Permanent address: SAME AS BELOW", "Present address: SAME AS ABOVE",
                "NATIONALITY: INDIAN", "OCCUPATION: SALARIED", "MARITAL STATUS: MARRIED", "GENDER: F", "GENDER: M",
                "DOB: 12/04/1988", "KYC: VERIFIED", "PIN: verified", "Status: ACTIVE", "Relationship: SELF",
                "A/c type: SAVINGS", "Branch: MAIN", "Category: GENERAL"]

# Titles and ranks that stay outside the name span.
RANKS = ["Lt Col", "LT COL", "Col.", "Capt.", "Maj.", "Prof.", "Adv.", "Er.", "CA", "Justice", "Brig.", "Cdr."]

# Particles and honorifics that follow a name in Indian languages (not part of the name).
NAME_PARTICLES = [" garu", " gariki", " garini", " ji", " ji ne", " madam", " sir", " anna", " akka", " didi", " bhai",
                  " bhaiya", " aunty", " uncle", "-ku", " kitta", " avrige", " avaru", " saab", " ko", " ka", " ki",
                  " se", " ne", " da", " di", " babu", " amma", " appa"]

# Deities, idols and branded clinics: not people.
DEITIES = ["Lakshmi Devi", "Durga Devi", "Saraswati", "Ganesha", "Venkateswara Swamy", "Sai Baba", "Hanuman", "Krishna",
           "Murugan", "Ayyappa", "Shiva", "Kali Maa", "Balaji"]
DEITY_ITEMS = ["idol", "photo frame", "silver coin", "pooja kit", "calendar", "locket", "statue"]
CLINIC_BRANDS = ["Dr Lal PathLabs", "Dr. Agarwal's Eye Hospital", "Dr Batra's", "Dr. Mehta's Hospitals",
                 "Thyrocare", "Metropolis Labs", "Vijaya Diagnostics", "SRL Diagnostics"]

# Address phrases relative to landmarks in Indian languages (romanised).
LANDMARK_LOCAL = ["ramalayam venaka", "temple daggara", "post office hinde", "masjid ke paas", "mandir ke peeche",
                  "school pakkana", "church edurugaa", "bus stand mundu", "water tank daggara", "panchayat office pakka"]
