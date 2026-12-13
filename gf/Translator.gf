abstract Translator = {
  flags startcat = Sentence ;

  cat
    Sentence ;
    Entity ;
    Action ;

  fun
    Girl : Entity ;
    Teacher : Entity ;
    Letter : Entity ;
    Book : Entity ;

    Read : Action ;
    Write : Action ;

    Present : Entity -> Action -> Entity -> Sentence ;
    Past : Entity -> Action -> Entity -> Sentence ;
    PresentNegative : Entity -> Action -> Entity -> Sentence ;
}
